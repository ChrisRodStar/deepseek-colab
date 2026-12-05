"""Validate, package, and launch the Colab VM payload."""

import io
import os
import re
import tarfile
import time

from .config import KEY_FILE, SETTINGS, VM_DIR
from .credentials import hf_token
from .errors import StartError
from .model_profiles import profile


BOOT_KEYS = ('CTX', 'UBATCH', 'MMPROJ', 'MOE_CACHE_MIB', 'DYN', 'DMA', 'DRAFT', 'UNCENSOR', 'WORKERS')


def vm_files():
    out = []
    for d, dirs, files in os.walk(VM_DIR):
        dirs[:] = sorted(x for x in dirs if x != '__pycache__')
        out += [os.path.relpath(os.path.join(d, f), VM_DIR).replace(os.sep, '/') for f in sorted(files) if not f.endswith('.pyc')]
    return out


def pin_source():
    """Use the original filename when LLM_VM_DIR points to an older payload."""
    legacy = 'pin.c'
    if not os.path.exists(os.path.join(VM_DIR, 'pin_model_pages.c')) and os.path.isfile(os.path.join(VM_DIR, legacy)):
        return legacy
    return 'pin_model_pages.c'


def missing_vm_files():
    """Find missing payload files before allocating a Colab GPU."""
    files = set(vm_files())
    required = {'boot.sh', 'patches/series', pin_source()}
    pending = {'boot.sh'}
    scanned = set()
    while pending:
        script = pending.pop()
        scanned.add(script)
        if script not in files:
            continue
        with open(os.path.join(VM_DIR, script), encoding='utf-8', errors='replace') as source:
            refs = set(re.findall(r'(?:\$V|/content/vm)/([\w.-]+\.(?:py|sh|txt|c))\b', source.read()))
        required.update(refs)
        pending.update(name for name in refs - scanned if name.endswith('.sh'))
    if 'patches/series' in files:
        with open(os.path.join(VM_DIR, 'patches', 'series'), encoding='utf-8') as series:
            for line in series:
                entry = line.strip()
                if entry and not entry.startswith('#'):
                    required.add('patches/' + entry)
    return sorted(required - files)


def build_bundle(path):
    """Writes the VM tarball with LF line endings (Windows checkouts may have CRLF) and fixed file modes."""
    items = [(os.path.join(VM_DIR, f), 'vm/' + f, 0o644, None) for f in vm_files()] + [(KEY_FILE, 'secrets/key', 0o600, None)]
    token = hf_token()
    if token:
        items.append((None, 'secrets/hf_hdr', 0o600, ('Authorization: Bearer %s\n' % token).encode()))
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_BINARY', 0), 0o600)
    with os.fdopen(fd, 'wb') as f, tarfile.open(fileobj=f, mode='w:gz') as tar:
        for src, arc, mode, data in items:
            if src:
                with open(src, 'rb') as fh:
                    data = fh.read().replace(b'\r\n', b'\n')
            ti = tarfile.TarInfo(arc)
            ti.size, ti.mode, ti.mtime = len(data), mode, int(time.time())
            tar.addfile(ti, io.BytesIO(data))


def boot_vars():
    env = dict(profile(), UNCENSOR='1' if SETTINGS['uncensor'] else '0')
    env.update({k: os.environ[k] for k in BOOT_KEYS if k in os.environ})
    for kv in os.environ.get('LLM_BOOT_ENV', '').split():
        k, sep, v = kv.partition('=')
        if not sep:
            raise StartError('LLM_BOOT_ENV entry without "=": ' + kv)
        env[k] = v
    for k, v in env.items():
        if not re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', k) or "'" in v:
            raise StartError('bad boot env %s: names must be shell words, values must not contain single quotes' % k)
    return env


def boot_env():
    return ' '.join("%s='%s'" % (k, v) for k, v in boot_vars().items())


def boot_cmd(envs):
    return ('cd /content && umask 077 && tar xzf bundle.tgz && rm -f bundle.tgz && chmod 700 secrets && chmod 600 secrets/* && '
            'gcc -shared -fPIC -O2 -o vm/libpin.so vm/%s -ldl -lpthread && '
            'mkdir -p res && (test ! -f res/timeline.txt || mv res/timeline.txt res/timeline.prev.txt) && (%s setsid nohup bash vm/boot.sh > res/boot.out 2>&1 < /dev/null &) && echo BOOT_STARTED' % (pin_source(), envs))
