"""Command dispatch and local endpoint commands."""

import http.client
import json
import os
import re
import shutil
import sys
import time

from . import colab
from .colab import (
    COLAB_CLI,
    G4_CU_PER_HOUR,
    colab_cmd,
    colab_login,
    colab_present,
    compute_usage,
    install_colab,
    patch_colab_ssh,
    run_remote,
    session_alive,
)
from . import config
from .config import (
    HOST,
    KEY_FILE,
    LOG,
    MIN_BALANCE,
    NAME,
    RESUME_TRIES,
    ROOT,
    SETTINGS,
    SETTINGS_FILE,
    STATE,
)
from .console import (
    Live,
    TTY,
    choose_settings,
    command_hint,
    follow,
    glyph,
    init_console,
    minutes,
    mmss,
    paint,
    settings_summary,
    units,
)
from .credentials import api_key, ensure_credentials
from .http_client import http_call
from .logging import ECHO, log, redact
from .model_profiles import LAYOUTS, choice, describe, layout, profile
from .opencode import cmd_opencode, write_opencode
from .processes import CHILD_ENV, alive, find_tool, kill_tree, spawn_detached
from .server import UPSTREAM_TIMEOUT, serve
from .session import stop_cloud, stop_details
from .state import load_session, read_bytes, release_lock, serve_running, take_lock
from .watchdog import run_watchdog


USAGE = '''usage: python3 llm.py COMMAND [--fast] [--wait MIN]
  up            set up on first use, start the GPU and print the endpoint (base URL, API key, models)
  down          stop the GPU and the local endpoint
  status        endpoint state, Colab balance and session
  watch         live view: GPU on or off, idle countdown to the auto-stop, cost so far (up shows it too)
  settings      change the saved defaults: image input, context, reasoning effort, idle stop, hard stop, uncensored
  ask TEXT      send one question and stream the answer (--max for reasoning effort max)
  opencode ...  start opencode with this endpoint configured, in any shell; arguments go to opencode
  logs          local log plus the GPU's boot timeline and server log
  setup         install and log in only, start nothing
  serve         run the endpoint in the foreground (Ctrl+C stops the GPU too)
  --fast        this run only: text only, 131K context, the faster layout (118.7 instead of 105.6 tok/s)
  --wait MIN    with up or serve: when Colab's G4 pool is full, keep asking for a machine for up to MIN minutes
env: LLM_PORT (18080) LLM_IDLE_MIN (10) LLM_MAX_HOURS (6) LLM_MIN_BALANCE (5) LLM_IMAGES (0|1) LLM_CONTEXT (4096-262144)
     LLM_PROFILE (default|fast presets) LLM_BIND (127.0.0.1) LLM_WAIT_MIN (0) LLM_RESUME_TRIES (3)
     HF_TOKEN (optional Hugging Face token for the downloads; or state/hf_token) LLM_YES=1 (answer yes to install prompts) LLM_BOOT_ENV ("K=V ...")
     LLM_SESSION LLM_COLAB LLM_STATE LLM_VM_DIR; tests: LLM_SSH_CMD LLM_TUNNEL_PORT LLM_POLL_S LLM_WAIT_GAP'''


def control_call(port, path, body, timeout):
    data = None if body is None else json.dumps(body).encode()
    return http_call(port, 'GET' if body is None else 'POST', path, data,
                     {'Authorization': 'Bearer ' + api_key(), 'Content-Type': 'application/json'}, timeout, HOST)


def watch(port):
    """Live view until Ctrl+C: one status line with the idle countdown, plus a line for each start and stop."""
    if not TTY[0]:
        return
    print(paint('\n  Ctrl+C closes this view; the endpoint keeps running.\n', 'dim'))
    live, prev, dots = Live(), None, (glyph('●', '*'), glyph('◌', '~'), glyph('○', 'o'))
    try:
        while True:
            try:
                conn, r = control_call(port, '/_llm/status', None, 5)
                st = json.loads(r.read())
                conn.close()
            except (OSError, ValueError, http.client.HTTPException):
                live.line('  %s  the endpoint has stopped' % paint(time.strftime('%H:%M'), 'dim'))
                return
            state = 'ready' if st['state'].startswith('ready') else st['state']
            if prev and state != prev:
                live.line('  %s  %s' % (paint(time.strftime('%H:%M'), 'dim'), watch_event(prev, state, st)))
            prev = state
            spent = 'ran %s · %s' % (mmss(st['ran']), units(st['cu'])) if st.get('ran') is not None else ''
            if state == 'ready':
                left = min(st['idle_stop_min'] * 60 - st['idle_s'], st['max_hours'] * 3600 - (st['ran'] or 0))
                doing = ('answering %d request%s' % (st['active'], '' if st['active'] == 1 else 's') if st['active']
                         else 'idle %s · stops in %s' % (mmss(st['idle_s']), mmss(left)))
                live.put([('  ', ()), (dots[0] + ' GPU running', ('green', 'bold')), ('   ' + doing + '   ', ()), (spent, ('dim',))])
            elif state in ('starting', 'stopping'):
                what = 'starting · ' + st['stage'] if state == 'starting' else 'stopping'
                live.put([('  ', ()), (dots[1] + ' GPU ' + what, ('cyan',)), ('   ' + spent, ('dim',))])
            else:
                live.put([('  ', ()), (dots[2] + ' GPU off', ('bold',)), ('   starts on the next request, about 4 minutes', ('dim',))])
            time.sleep(1)
    except KeyboardInterrupt:
        live.clear()
        print('\n  Closed the live view; the endpoint keeps running.\n  %s %s watch   %s %s down'
              % (paint('Live view', 'dim'), paint(command_hint(), 'cyan'), paint('Stop', 'dim'), paint(command_hint(), 'cyan')))


def watch_event(prev, state, st):
    stop = st.get('last_stop') or {}
    if state in ('stopping', 'off') and prev in ('ready', 'starting'):
        if st.get('last_error') and prev == 'starting':
            return paint('start failed: ' + st['last_error'], 'red')
        cost = ': ran %s, %s' % (mmss(stop['ran']), units(stop['cu'])) if stop.get('ran') is not None else ''
        why = 'after %s without requests' % minutes(st['idle_stop_min']) if stop.get('reason', '').startswith('idle') else stop.get('reason', '')
        return 'GPU stopped %s%s' % (why, cost)
    if state == 'starting':
        return 'GPU starting for a new request'
    if state == 'ready':
        return paint('GPU ready', 'green')
    return 'GPU ' + state


def setup():
    """First-run setup, idempotent: tools, Colab CLI, Google login, API key and ssh key; returns the Colab balance."""
    os.makedirs(STATE, mode=0o700, exist_ok=True)
    missing = [t for t in ('ssh', 'ssh-keygen') if not (shutil.which(t) or os.path.exists(find_tool(t)))]
    if missing:
        sys.exit('Missing %s. Install an OpenSSH client: Ubuntu/Debian "sudo apt install openssh-client", Fedora "sudo dnf install '
                 'openssh-clients", Windows "Add-WindowsCapability -Online -Name OpenSSH.Client~~~~0.0.1.0"' % ' and '.join(missing))
    if not colab_present():
        if not install_colab():
            sys.exit('The Colab CLI is needed. Install it with "uv tool install %s" (or pipx), then run this again.' % COLAB_CLI)
        colab.COLAB = colab_cmd()
        if not colab_present():
            sys.exit('Installed, but "colab" is not on PATH yet. Open a new terminal and run this again.')
    patch_colab_ssh()  # apply the colab ssh 403 workaround (#320) to the installed CLI
    bal, rate = compute_usage()
    if bal is None:
        if not (sys.stdin and sys.stdin.isatty()):
            sys.exit('The Colab CLI is installed but not logged in yet. Run this in a terminal: %s setup' % command_hint())
        print('\n%s: open the link below, sign in with the Google account of your Colab plan and paste the code here.'
              % paint('Google login (only once)', 'bold'), flush=True)
        colab_login()
        bal, rate = compute_usage()
        if bal is None:
            sys.exit('The login did not work. Try again: %s setup' % command_hint())
        print('%s Colab balance: %.1f compute units.\n' % (paint('Logged in.', 'bold', 'green'), bal), flush=True)
    ensure_credentials()
    write_opencode()
    return bal


def endpoint_info(port, bal=None):
    info, me_cmd = profile(), command_hint()
    rows = (('Base URL', 'http://%s:%d/v1' % (HOST, port)), ('API key', api_key()),
            ('Models', 'ds41 (effort %s) · ds41-max (effort max)' % SETTINGS['effort']),
            ('Context', '%s tokens per request · image input %s · about %s tok/s' % (
                '{:,}'.format(int(info['CTX']) // 2), 'on' if info['MMPROJ'] == '1' else 'off', LAYOUTS[layout(*choice())]['SPEED'])))
    print()
    for name, value in rows:
        print('  %-10s %s' % (name, paint(value, 'bold')))
    print()
    for name, value in (('Try it', me_cmd + ' ask "Hello!"'), ('opencode', me_cmd + ' opencode [project folder]'), ('Stop', me_cmd + ' down')):
        print('  %-10s %s' % (name, paint(value, 'cyan')))
    print('\n' + paint('  About %.0f compute units per hour%s · stops after %s without requests'
                       % (G4_CU_PER_HOUR, ' · balance %.1f' % bal if bal is not None else '', minutes(config.IDLE_MIN)), 'dim'))


def stopped_note(kind, rest):
    if kind != 'STOPPED':
        sys.exit('The GPU may still be running. Run this again: %s down' % command_hint())
    cu, ran = (rest.split() + ['None', 'None'])[:2]
    done = paint(glyph('✓', '+') + ' Stopped', 'bold', 'green')
    print(done + (' · the GPU ran %s · %s' % (mmss(float(ran)), units(float(cu))) if cu != 'None'
                  else ' · nothing is running or billed now'))


def cmd_setup():
    bal = setup()
    print('Setup done. Colab balance: %.1f compute units, about %.0f GPU hours.' % (bal, bal / G4_CU_PER_HOUR))
    print('Next: %s up' % command_hint())


def cmd_up():
    print(paint('DeepSeek V4.1 Flash on Colab', 'bold') + '\n')
    bal = setup()
    held = serve_running()
    if held and held.get('choice') != list(choice()):
        sys.exit('The endpoint runs with %s. To change that, stop it first: %s down'
                 % (describe(*held['choice']) if held.get('choice') else 'other settings', command_hint()))
    if bal < MIN_BALANCE and not (held and load_session()):
        sys.exit('Colab balance %.2f compute units is below LLM_MIN_BALANCE %.0f' % (bal, MIN_BALANCE))
    if not held:
        choose_settings()
        with open(os.path.join(STATE, 'serve.out'), 'wb') as out:
            p = spawn_detached([sys.executable, os.path.join(ROOT, 'llm.py'), 'serve', '--detached'], out)
        t0 = time.time()
        while not held:
            if p.poll() is not None or time.time() - t0 > 30:
                sys.exit('The local endpoint did not start: %s' % (read_bytes(os.path.join(STATE, 'serve.out')) or b'').decode('utf-8', 'replace'))
            time.sleep(0.3)
            held = serve_running()
    pending = load_session()
    conn, r = control_call(held['port'], '/_llm/up', {'wait': config.WAIT_MIN}, 120)
    resuming = bool(pending and pending.get('resume'))
    if resuming:
        header = paint('Resuming the Colab G4 GPU', 'bold') + paint(' · picking up where the last boot failed', 'dim')
    else:
        header = paint('Starting a Colab G4 GPU', 'bold') + paint(' · about 4 minutes' + (
            '' if config.WAIT_MIN <= 0 else ', waiting up to %s for a free machine' % minutes(config.WAIT_MIN)), 'dim')
    kind, rest = follow(r, header)
    conn.close()
    if kind != 'READY':
        print(paint('Start failed: ' + (rest or 'the local endpoint closed the connection'), 'red'))
        kept = load_session()
        if kept and kept.get('resume'):
            print(paint('The G4 is kept running; run %s up again to resume on it (try %d of %d)'
                        % (command_hint(), kept['resume'], RESUME_TRIES), 'dim'))
        sys.exit(1)
    secs = int(rest or 0)
    print(paint('%s The GPU is already running' % glyph('●', '*') if secs < 2 else '\n%s Ready after %s' % (glyph('✓', '+'), mmss(secs)),
                'bold', 'green'))
    endpoint_info(held['port'], bal)
    watch(held['port'])


def cmd_down(everything=False):
    held = serve_running()
    if held:
        leave = everything or bool(held.get('detached'))
        try:
            conn, r = control_call(held['port'], '/_llm/down', {'exit': leave}, 120)
            kind, rest = follow(r)
            conn.close()
            t0 = time.time()
            while leave and alive(held) and time.time() - t0 < 30:
                time.sleep(0.3)
            if leave and alive(held):
                kill_tree(int(held['pid']), hard=True)
            return stopped_note(kind, rest)
        except (OSError, http.client.HTTPException) as e:
            log('endpoint pid %s did not answer (%s); killing it and stopping directly' % (held['pid'], e.__class__.__name__))
            kill_tree(int(held['pid']), hard=True)
            time.sleep(1)
    held = take_lock({'port': 0})
    if held:
        sys.exit('Another llm.py command holds the lock (pid %s).' % held.get('pid'))
    try:
        still = stop_cloud(load_session(), 'down')
    finally:
        release_lock()
    cu, ran = stop_details.pop('stopped', (None, None))
    stopped_note('STILL' if still else 'STOPPED', '%s %s' % (cu, ran))


def cmd_status():
    held, rows = serve_running(), []
    if held:
        try:
            conn, r = control_call(held['port'], '/_llm/status', None, 10)
            st = json.loads(r.read())
            conn.close()
            gpu = {'off': 'off, starts on the next request', 'starting': 'starting: ' + st['stage']}.get(st['state'], st['state'])
            if st['state'].startswith('ready'):
                gpu = '%s, idle %s of %s, %d request%s served, ran %s, %s' % (
                    st['state'], mmss(st['idle_s']), minutes(st['idle_stop_min']), st['served'], '' if st['served'] == 1 else 's',
                    mmss(st['ran'] or 0), units(st['cu'] or 0))
            rows += [('Endpoint', 'http://%s:%d/v1 · %s' % (HOST, held['port'], describe(*held['choice']) if held.get('choice') else '')),
                     ('GPU', gpu)]
            if st.get('last_error'):
                rows.append(('Last error', st['last_error']))
        except (OSError, ValueError, KeyError, http.client.HTTPException) as e:
            rows.append(('Endpoint', 'pid %s not answering (%s)' % (held['pid'], e.__class__.__name__)))
    else:
        rows.append(('Endpoint', 'not running (start it: %s up)' % command_hint()))
    bal, rate = compute_usage()
    rows.append(('Colab', 'session %s %s, balance %s compute units' % (NAME, 'running' if session_alive() else 'not running',
                                                                        '%.1f' % bal if bal is not None else 'unknown')))
    if held and os.path.exists(KEY_FILE):
        rows.append(('API key', api_key()))
    for name, value in rows:
        print('  %-10s %s' % (name, value))


def cmd_logs():
    raw = read_bytes(LOG)
    print(redact(raw.decode('utf-8', 'replace')[-3000:]) if raw is not None else '(no local log)')
    if session_alive():
        rc, out = run_remote('cat /content/res/timeline.txt; echo "--- build ---"; cat /content/res/build.txt 2>/dev/null; '
                      'echo "--- cmake ---"; tail -n 20 /content/res/build_cmake.log 2>/dev/null; '
                      'echo "--- make ---"; tail -n 30 /content/res/build_make.log 2>/dev/null; '
                      'echo "--- server ---"; tail -n 25 /content/res/server.log 2>/dev/null', 40)
        print(redact(out))


def cmd_settings():
    if serve_running():
        sys.exit('The endpoint is running with: %s\nStop it first to change them: %s down' % (settings_summary(), command_hint()))
    if not (sys.stdin and sys.stdin.isatty()):
        sys.exit('Settings: %s\nChange them in a terminal, or edit %s' % (settings_summary(), SETTINGS_FILE))
    choose_settings(force=True)


def cmd_watch():
    held = serve_running()
    if not held:
        sys.exit('The endpoint is not running. Start it first: %s up' % command_hint())
    if not TTY[0]:
        sys.exit('watch needs a terminal; use "%s status" for a snapshot' % command_hint())
    watch(held['port'])


def cmd_ask(words):
    held = serve_running()
    if not held:
        sys.exit('The endpoint is not running. Start it first: %s up' % command_hint())
    model = 'ds41-max' if '--max' in words else 'ds41'
    body = {'model': model, 'stream': True, 'messages': [{'role': 'user', 'content': ' '.join(w for w in words if w != '--max') or 'Hello!'}]}
    conn, r = http_call(held['port'], 'POST', '/v1/chat/completions', json.dumps(body).encode(),
                        {'Authorization': 'Bearer ' + api_key(), 'Content-Type': 'application/json'}, UPSTREAM_TIMEOUT, HOST)
    if r.status != 200:
        sys.exit('HTTP %d: %s' % (r.status, r.read()[:500].decode('utf-8', 'replace')))
    live, part, timings = Live(), None, None
    for raw in r:
        line = raw.decode('utf-8', 'replace').strip()
        wait = re.match(r': starting gpu vm \((\d+) s\)', line)
        if wait:
            live.show(mmss(wait.group(1)), 'starting the GPU, about 4 minutes')
        if not line.startswith('data: {'):
            continue
        event = json.loads(line[6:])
        if event.get('error'):
            live.clear()
            sys.exit('\nerror: %s' % event['error'].get('message', event['error']))
        timings = event.get('timings') or timings
        for completion in event.get('choices', []):
            delta = completion.get('delta') or {}
            # the reasoning is shown dimmed on a terminal and left out on a pipe
            for kind, text in (('think', delta.get('reasoning_content')), ('say', delta.get('content'))):
                if not text or (kind == 'think' and not TTY[0]):
                    continue
                live.clear()
                if part not in (None, kind):
                    sys.stdout.write('\n\n')
                part = kind
                sys.stdout.write(paint(text, 'dim') if kind == 'think' else text)
                sys.stdout.flush()
    conn.close()
    print()
    if timings and timings.get('predicted_n'):
        print(paint('%s: %d tokens at %.1f tokens/s' % (model, timings['predicted_n'], timings.get('predicted_per_second', 0)), 'dim'))


def main():
    args = sys.argv[1:]
    cmd = args[0] if args else 'help'
    if sys.stdout is not None and hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    if '--fast' in args and cmd not in ('ask', 'opencode'):
        os.environ['LLM_PROFILE'] = CHILD_ENV['LLM_PROFILE'] = 'fast'
    for i, a in enumerate(args):
        raw = a.split('=', 1)[1] if a.startswith('--wait=') else (args[i + 1] if a == '--wait' and i + 1 < len(args) else None)
        if raw is not None:
            try:
                config.WAIT_MIN = max(0.0, float(raw))
            except ValueError:
                sys.exit('--wait takes minutes, for example: %s up --wait 30' % command_hint())
            os.environ['LLM_WAIT_MIN'] = CHILD_ENV['LLM_WAIT_MIN'] = str(config.WAIT_MIN)
    os.makedirs(STATE, mode=0o700, exist_ok=True)
    init_console()
    commands = {'up': cmd_up, 'down': lambda: cmd_down('--all' in args), 'status': cmd_status, 'logs': cmd_logs, 'setup': cmd_setup,
                'settings': cmd_settings, 'watch': cmd_watch,
                'ask': lambda: cmd_ask(args[1:]), 'opencode': lambda: cmd_opencode(args[1:])}
    try:
        if cmd == 'serve':
            serve('--detached' in args)
        elif cmd == '_watchdog' and len(args) == 4:
            ECHO[0] = False
            run_watchdog(args[1], float(args[2]), float(args[3]))
        elif cmd in commands:
            commands[cmd]()
        else:
            sys.exit(USAGE)
    except KeyboardInterrupt:
        print()
        if cmd == 'up' and serve_running():
            print('Interrupted. The GPU may keep starting in the background. Stop it with: %s down' % command_hint())
        sys.exit(130)
