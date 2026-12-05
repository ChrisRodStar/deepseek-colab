"""Local OpenAI-compatible HTTP proxy and CLI control endpoints."""

import hmac
import http.client
import json
import os
import signal
import socket
import socketserver
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import config
from .config import BIND, HOST, KEY_FILE, LOOPBACK, NAME, PORT, SESSION
from .credentials import api_key
from .http_client import http_call
from .logging import ECHO, log
from .model_profiles import choice, describe, model_efforts, profile
from .processes import IS_WIN
from .session import SessionManager, stop_details
from .state import release_lock, take_lock


MAX_BODY, UPSTREAM_TIMEOUT = 64 << 20, 3600
HOP = {'connection', 'keep-alive', 'proxy-connection', 'proxy-authorization', 'te', 'trailer', 'transfer-encoding', 'upgrade',
       'content-length', 'host', 'accept-encoding', 'expect', 'server', 'date'}


def with_effort(body):
    """The model name ds41-max means reasoning effort max for clients that do not send reasoning_effort themselves."""
    try:
        req = json.loads(body)
    except ValueError:
        return body
    if not isinstance(req, dict) or req.get('reasoning_effort') is not None:
        return body
    effort = dict(model_efforts()).get(req.get('model'))
    if effort is None or effort == '50':
        return body
    req['reasoning_effort'] = effort
    return json.dumps(req).encode()


def error_obj(code, msg, kind='unavailable_error'):
    return {'error': {'code': code, 'message': msg, 'type': kind}}


class ProxyRequestHandler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    timeout = 900
    disable_nagle_algorithm = True
    server_version, sys_version = 'llm-proxy', ''

    def setup(self):
        self.request.settimeout(30)
        BaseHTTPRequestHandler.setup(self)

    def log_message(self, *args):
        pass

    def chunk(self, data):
        self.wfile.write(b'%x\r\n%s\r\n' % (len(data), data))

    def send_json(self, code, obj):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def start_chunked(self, ctype):
        self.send_response(200)
        self.send_header('Content-Type', ctype)
        self.send_header('Cache-Control', 'no-cache')
        self.send_header('Transfer-Encoding', 'chunked')
        self.end_headers()

    def fail(self, code, msg, sse=False, obj=None):
        obj = obj or error_obj(code, msg)
        if not sse:
            return self.send_json(code, obj)
        try:
            self.chunk(b'data: ' + json.dumps(obj).encode() + b'\n\n')
            self.wfile.write(b'0\r\n\r\n')
        except OSError:
            pass
        self.close_connection = True

    def authed(self):
        got = self.headers.get('Authorization', '').encode()
        if hmac.compare_digest(got, ('Bearer ' + api_key()).encode()):
            return True
        self.send_json(401, error_obj(401, 'Invalid API Key', 'authentication_error'))
        return False

    def read_body(self):
        try:
            if 'chunked' in self.headers.get('Transfer-Encoding', '').lower():
                parts, total = [], 0
                while True:
                    n = int(self.rfile.readline(1024).split(b';')[0].strip(), 16)
                    if n == 0:
                        while self.rfile.readline(1024) not in (b'\r\n', b'\n', b''):
                            pass
                        return b''.join(parts)
                    total += n
                    if total > MAX_BODY:
                        break
                    parts.append(self.rfile.read(n))
                    self.rfile.readline(8)
            else:
                n = int(self.headers.get('Content-Length') or 0)
                if n <= MAX_BODY:
                    return self.rfile.read(n) if n > 0 else b''
            self.close_connection = True
            self.fail(413, 'request body too large', obj=error_obj(413, 'request body too large', 'invalid_request_error'))
        except ValueError:
            self.close_connection = True
            self.fail(400, 'bad request body', obj=error_obj(400, 'bad request body', 'invalid_request_error'))
        return None

    def do_GET(self):
        self.route(None)

    def do_POST(self):
        body = self.read_body()
        if body is not None:
            self.route(body)

    def host_ok(self):
        # on loopback, only local host names: a web page that rebinds its DNS name to 127.0.0.1 cannot reach the endpoint
        host = (self.headers.get('Host') or '').lower()
        name = host.split(']')[0] + ']' if host.startswith('[') else host.rsplit(':', 1)[0]
        return not LOOPBACK or name in ('', '127.0.0.1', 'localhost', '[::1]')

    def models(self):
        info = profile()
        return {'object': 'list', 'data': [{'id': m, 'object': 'model', 'owned_by': 'llm.py', 'created': 0, 'reasoning_effort': e,
                                            'context_length': int(info['CTX']) // 2, 'image_input': info['MMPROJ'] == '1'} for m, e in model_efforts()]}

    def route(self, body):
        mgr, path = self.server.mgr, self.path.split('?')[0]
        if not self.host_ok():
            return self.fail(403, 'unexpected Host header', obj=error_obj(403, 'unexpected Host header', 'permission_error'))
        if path.startswith('/_llm/'):
            return self.control(path, body)
        if path == '/v1/models' and body is None:
            if self.authed():
                self.send_json(200, self.models())
            return
        if body and path == '/v1/chat/completions':
            body = with_effort(body)
        if body is not None and path.startswith('/v1/'):
            if self.authed():
                t0 = time.time()
                self.held(body)
                log('%s %s done in %.1f s' % (self.command, path, time.time() - t0), echo=False)
            return
        if body is None and mgr.ready():
            return self.forward(None)
        if body is not None and mgr.enter():
            try:
                return self.forward(body)
            finally:
                mgr.leave()
        if path in ('/health', '/v1/health'):
            return self.send_json(503, dict(error_obj(503, 'gpu vm %s' % mgr.state), status=mgr.state))
        self.fail(503, 'gpu vm %s; a POST to /v1/... starts it' % mgr.state)

    def held(self, body):
        mgr = self.server.mgr
        if mgr.enter():
            try:
                return self.forward(body)
            finally:
                mgr.leave()
        stream = False
        try:
            stream = bool(json.loads(body).get('stream')) if body else False
        except (ValueError, AttributeError):
            pass
        if not stream:
            err = mgr.acquire()
            if err:
                return self.fail(503, err)
        else:
            self.start_chunked('text/event-stream')
            tick = lambda n: self.chunk(b': starting gpu vm (%d s)\n\n' % n)
            try:
                tick(0)
                err = mgr.acquire(tick)
            except OSError:
                self.close_connection = True
                return
            if err:
                return self.fail(503, err, sse=True)
        try:
            self.forward(body, sse=stream)
        finally:
            mgr.leave()

    def forward(self, body, sse=False):
        """Sends the request through the tunnel and pipes the answer back; sse means 200 and SSE headers were already sent."""
        mgr = self.server.mgr
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP}
        for attempt in range(2):
            try:
                conn, resp = http_call(mgr.port, self.command, self.path, body, headers, UPSTREAM_TIMEOUT)
                break
            except (OSError, http.client.HTTPException) as e:
                if attempt == 0 and mgr.tunnel_failed():
                    continue
                return self.fail(502, 'upstream unreachable (%s)' % e.__class__.__name__, sse)
        try:
            if sse:
                if resp.status != 200:
                    raw = resp.read()
                    try:
                        obj = json.loads(raw)
                    except ValueError:
                        obj = None
                    if not isinstance(obj, dict) or 'error' not in obj:
                        obj = error_obj(resp.status, raw.decode('utf-8', 'replace')[:500], 'upstream_error')
                    return self.fail(resp.status, '', True, obj)
                self.pipe(resp, True)
                return
            self.send_response(resp.status, resp.reason)
            for k, v in resp.getheaders():
                if k.lower() not in HOP:
                    self.send_header(k, v)
            n = resp.getheader('Content-Length')
            if n is not None and not resp.chunked:
                self.send_header('Content-Length', n)
                self.end_headers()
                self.pipe(resp, False)
            else:
                self.send_header('Transfer-Encoding', 'chunked')
                self.end_headers()
                self.pipe(resp, True)
        except (OSError, http.client.HTTPException):
            self.close_connection = True
        finally:
            conn.close()

    def pipe(self, resp, chunked):
        while True:
            data = resp.read1(65536) if chunked else resp.read(65536)
            if not data:
                break
            if chunked:
                self.chunk(data)
            else:
                self.wfile.write(data)
        if chunked:
            self.wfile.write(b'0\r\n\r\n')

    def control(self, path, body):
        if not self.authed():
            return
        mgr = self.server.mgr
        if path == '/_llm/status':
            return self.send_json(200, mgr.status())
        if path not in ('/_llm/up', '/_llm/down') or body is None:
            return self.fail(404, 'unknown control request', obj=error_obj(404, 'unknown control request', 'not_found_error'))
        self.start_chunked('text/plain; charset=utf-8')
        say = lambda text: self.chunk((text + '\n').encode())
        try:
            if path == '/_llm/up':
                # protocol for cmd_up: "step SECONDS LABEL", "wait SECONDS ACTIVITY", then "READY SECONDS" or "FAILED MESSAGE"
                try:
                    opts = json.loads(body or b'{}')
                except ValueError:
                    opts = {}
                if isinstance(opts.get('wait'), (int, float)):
                    with mgr.cond:
                        mgr.wait_s = max(0.0, float(opts['wait']))  # --wait: how long this start may queue for a G4
                with mgr.cond:
                    joined = mgr.state == 'starting'
                    t0, sent = (mgr.begun if joined else time.time()), [0 if joined else len(mgr.steps)]

                def steps():
                    done = mgr.steps
                    sent[0] = 0 if sent[0] > len(done) else sent[0]
                    for key, at, label in done[sent[0]:]:
                        if label:
                            say('step %d %s' % (max(0, at - t0), label))
                    sent[0] = len(done)

                def tick(n):
                    steps()
                    say('wait %d %s' % (n, mgr.activity()))
                err = mgr.acquire(tick, every=1, retry_retained=True)
                if not err:
                    mgr.leave(served=0)
                    steps()
                say('FAILED ' + err if err else 'READY %d' % (time.time() - t0))
                self.wfile.write(b'0\r\n\r\n')
                return
            try:
                opts = json.loads(body or b'{}')
            except ValueError:
                opts = {}
            stop_details.pop('stopped', None)
            mgr.request_stop('down')
            still = mgr.wait_off(lambda n: say('wait %d stopping the GPU' % n), every=1)
            cu, ran = stop_details.pop('stopped', (None, None))
            say('STILL' if still else 'STOPPED %s %s' % (cu, ran))
            self.wfile.write(b'0\r\n\r\n')
            if opts.get('exit'):
                self.close_connection = True
                threading.Thread(target=self.server.shutdown, daemon=True).start()
        except OSError:
            self.close_connection = True


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = not IS_WIN

    def server_bind(self):
        if IS_WIN:
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]

    def handle_error(self, request, client_address):
        e = sys.exc_info()[1]
        if not isinstance(e, (OSError, http.client.HTTPException)):
            log('handler error: %r' % e, echo=False)


def _interrupt(signum, frame):
    raise KeyboardInterrupt


def serve(detached=False):
    ECHO[0] = not detached
    if not os.path.exists(KEY_FILE):
        sys.exit('missing %s; run: python3 llm.py setup' % KEY_FILE)
    profile()
    held = take_lock({'port': PORT, 'detached': detached, 'choice': list(choice())})
    if held:
        sys.exit('llm.py serve is already running (pid %s, port %s)' % (held.get('pid'), held.get('port')))
    try:
        srv = ProxyServer((BIND, PORT), ProxyRequestHandler)
    except OSError as e:
        release_lock()
        sys.exit('cannot serve on %s:%d: %s (another program on this port? set LLM_PORT)' % (BIND, PORT, e))
    srv.mgr = SessionManager()
    for sig in ('SIGTERM', 'SIGBREAK', 'SIGHUP'):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), _interrupt)
    if os.path.exists(SESSION):
        srv.mgr.adopt()
    threading.Thread(target=srv.mgr.monitor, daemon=True).start()
    log('serve: http://%s:%d/v1, %s, session %s (idle stop %.1f min, hard stop %.1f h)'
        % (HOST, PORT, describe(*choice()), NAME, config.IDLE_MIN, config.MAX_HOURS))
    try:
        srv.serve_forever(0.5)
    except KeyboardInterrupt:
        log('serve: interrupted')
    finally:
        srv.server_close()
        try:
            srv.mgr.shutdown()
        except KeyboardInterrupt:
            log('serve: second interrupt, leaving the VM to the watchdog')
        release_lock()
        log('serve: exit')
