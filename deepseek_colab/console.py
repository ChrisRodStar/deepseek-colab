"""Terminal formatting and interactive settings."""

import json
import os
import shutil
import sys

from . import config
from .config import ROOT, SETTINGS, SETTINGS_FILE
from .model_profiles import LAYOUTS, choice, context_value, describe, layout, short_context
from .processes import IS_WIN, join_cmd


TTY, COLOR = [False], [False]


def init_console():
    """Colors and in-place status lines only on a real terminal; a pipe or NO_COLOR gets plain text."""
    TTY[0] = bool(sys.stdout and sys.stdout.isatty())
    if not TTY[0] or os.environ.get('NO_COLOR') or os.environ.get('TERM') == 'dumb':
        return
    if IS_WIN:
        try:
            import ctypes
            k32, mode = ctypes.windll.kernel32, ctypes.c_uint32()
            h = k32.GetStdHandle(-11)
            if not (k32.GetConsoleMode(h, ctypes.byref(mode)) and k32.SetConsoleMode(h, mode.value | 4)):
                return
        except (AttributeError, OSError):
            return
    COLOR[0] = True


def paint(text, *styles):
    codes = {'bold': '1', 'dim': '2', 'red': '31', 'green': '32', 'cyan': '36'}
    return '\x1b[%sm%s\x1b[0m' % (';'.join(codes[s] for s in styles), text) if COLOR[0] else text


def glyph(fancy, plain):
    # the classic Windows console font lacks these symbols; Windows Terminal (WT_SESSION) has them
    utf = 'utf' in (getattr(sys.stdout, 'encoding', None) or '').lower()
    return fancy if utf and (not IS_WIN or os.environ.get('WT_SESSION')) else plain


def mmss(seconds):
    return '%d:%02d' % divmod(max(0, int(float(seconds))), 60)


def units(cu):
    return 'about %s compute units' % ('%.2f' % cu if cu < 1 else '%.1f' % cu)


def minutes(n):
    return '%g minute%s' % (n, '' if n == 1 else 's')


def command_hint():
    """This script's command as the user would type it here, for the hints we print."""
    py = 'python3'
    if IS_WIN:
        names = [n for n in ('python3', 'python') if shutil.which(n) and 'windowsapps' not in shutil.which(n).lower()]
        py = names[0] if names else 'py -3' if shutil.which('py') else join_cmd([sys.executable])
    elif not shutil.which('python3'):
        py = join_cmd([sys.executable])
    here = os.path.normcase(os.path.abspath(os.getcwd())) == os.path.normcase(ROOT)
    return py + ' ' + ('llm.py' if here else join_cmd([os.path.join(ROOT, 'llm.py')]))


class Live:
    """The one status line under the step list: redrawn in place on a terminal, silent on a pipe."""

    def __init__(self):
        self.width, self.n = 0, 0

    def clear(self):
        if self.width:
            sys.stdout.write('\r' + ' ' * self.width + '\r')
            self.width = 0

    def put(self, parts):
        """Draws (text, styles) parts; a line wider than the terminal is cut and drawn without colors."""
        if not TTY[0]:
            return
        cols, plain = shutil.get_terminal_size((80, 24)).columns - 1, ''.join(t for t, styles in parts)
        self.clear()
        sys.stdout.write(plain[:cols] if len(plain) > cols else ''.join(paint(t, *styles) for t, styles in parts))
        sys.stdout.flush()
        self.width = min(len(plain), cols)

    def show(self, when, text):
        spin = glyph('⣾⣽⣻⢿⡿⣟⣯⣷', '|/-\\')
        self.n += 1
        self.put([('  ', ()), ('%5s' % when, ('dim',)), ('  ', ()), (spin[self.n % len(spin)], ('cyan',)), ('  ' + text, ())])

    def line(self, text):
        self.clear()
        print(text, flush=True)


def follow(resp, header=None):
    """Draws a start or stop stream: finished steps as lines, the current one as a live line; returns the final word and its rest."""
    live = Live()
    for raw in resp:
        kind, _, rest = raw.decode('utf-8', 'replace').strip().partition(' ')
        if kind in ('step', 'wait'):
            if header:
                print(header + '\n', flush=True)
                header = None
            when, _, text = rest.partition(' ')
            if kind == 'step':
                live.line('  %s  %s  %s' % (paint('%5s' % mmss(when), 'dim'), paint(glyph('✓', '+'), 'green'), text))
            else:
                live.show(mmss(when), text)
        elif kind:
            live.clear()
            return kind, rest
    live.clear()
    return '', ''


def confirm(question):
    if os.environ.get('LLM_YES') == '1':
        return True
    if not (sys.stdin and sys.stdin.isatty()):
        return False
    try:
        return input(question + ' [Y/n] ').strip().lower() in ('', 'y', 'yes')
    except EOFError:
        return False


def effort_value(text):
    """A reasoning effort DeepSeek V4.1 accepts: 1-100, low (50), high (75) or max; None otherwise."""
    t = str(text).strip().lower()
    return t if t in ('low', 'high', 'max') or (t.isdigit() and 1 <= int(t) <= 100) else None


def number(text, low, high):
    try:
        v = float(text)
    except ValueError:
        return None
    return (int(v) if v == int(v) else v) if low <= v <= high else None


def pick(label, hint, default, parse, options=()):
    """One row of the settings form, with options listed above it; asks again until the answer is valid."""
    for i, (key, text) in enumerate(options):
        print('  %s%s  %s' % (paint('%-12s' % (label if i == 0 else ''), 'bold'), paint(key, 'cyan'), text))
    row = '  %s%s%s %s ' % (paint('%-12s' % ('' if options else label), 'bold'), paint('%-30s' % hint, 'dim'),
                            paint('%6s' % ('[%s]' % default), 'cyan'), paint(glyph('›', '>'), 'cyan'))
    while True:
        try:
            text = input(row).strip().lower()
        except EOFError:
            text = ''
        value = parse(text or str(default))
        if value is not None:
            return value
        print('  %s%s' % (' ' * 12, paint('not valid, try again', 'red')))


def yes_no(text):
    return {'y': True, 'yes': True, 'n': False, 'no': False}.get(text)


def speed_note(images, context):
    """What the chosen pair runs at, and why a smaller context alone is not faster."""
    note = 'about %s tok/s' % LAYOUTS[layout(images, context)]['SPEED']
    if images:
        return note + ' · smaller contexts work but are not faster'
    return note + ('' if context <= 131072 else ' · text only up to 131K runs at %s tok/s' % LAYOUTS['fast']['SPEED'])


def settings_summary():
    return ' · '.join((describe(*choice()), 'effort %s' % SETTINGS['effort'], 'idle stop %g min' % config.IDLE_MIN, 'hard stop %g h' % config.MAX_HOURS,
                       'uncensored' if SETTINGS['uncensor'] else 'original model'))


def choose_settings(force=False):
    """On a terminal: the first start asks for each default, later starts show them and Enter keeps them; agents and pipes skip this."""
    if not (sys.stdin and sys.stdin.isatty()) or os.environ.get('LLM_YES') == '1':
        return
    if os.path.exists(SETTINGS_FILE) and not force:
        print('%s  %s' % (paint('Settings', 'bold'), settings_summary()))
        try:
            answer = input('%s%s %s ' % (' ' * 10, paint('Enter starts, c changes them', 'dim'), paint(glyph('›', '>'), 'cyan')))
        except EOFError:
            answer = ''
        print()
        if answer.strip().lower() not in ('c', 'change'):
            return
    print('%s  %s\n' % (paint('Settings', 'bold'), paint('Enter keeps the value in brackets', 'dim')))
    old, new = SETTINGS, dict(SETTINGS)
    new['images'] = pick('Images', 'image input, y or n', 'y' if old['images'] else 'n', yes_no)
    new['context'] = pick('Context', '32K, 64K, 131K or 262K', short_context(context_value(old['context']) or 262144), context_value)
    print('  %s%s' % (' ' * 12, paint(speed_note(new['images'], new['context']), 'dim')))
    new['effort'] = pick('Effort', 'ds41: 1-100, low, high, max', old['effort'], effort_value)
    new['idle_min'] = pick('Idle stop', 'minutes, 1-120', old['idle_min'], lambda t: number(t, 1, 120))
    new['max_hours'] = pick('Hard stop', 'hours, 1-24', old['max_hours'], lambda t: number(t, 1, 24))
    new['uncensor'] = pick('Model', 'y uncensored, n original', 'y' if old['uncensor'] else 'n', yes_no)
    with open(SETTINGS_FILE, 'w') as f:
        json.dump(new, f, indent=2)
    SETTINGS.update(new)
    config.IDLE_MIN = float(os.environ.get('LLM_IDLE_MIN') or new['idle_min'])
    config.MAX_HOURS = float(os.environ.get('LLM_MAX_HOURS') or new['max_hours'])
    print('\n  %s Saved%s\n' % (paint(glyph('✓', '+'), 'green'), paint(' · change them later: %s settings' % command_hint(), 'dim')))
