"""
Capture stdout/stderr of scheduled tasks (added 2026-11-23).

Every PaperTrading-*/LiveTrading-* task runs under pythonw.exe, where
sys.stdout and sys.stderr are None: print() output and uncaught tracebacks
vanish, and the only trace of a failure is the task's exit code. Importing
this module (`import src.tasklog`) redirects both streams to
logs/tasks/<script name>.log, each line prefixed with a UTC timestamp.

It does nothing when a console is attached (manual runs keep printing to the
terminal), and never raises: a logging problem must not stop a trading task.
One backup is kept; a file is rotated when it exceeds MAX_BYTES.
"""
import os
import sys
from datetime import datetime, timezone

MAX_BYTES = 2_000_000
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'logs', 'tasks')


class _Stamped:
    """Text stream that prefixes every line with a UTC timestamp."""
    encoding = 'utf-8'

    def __init__(self, fh):
        self._fh = fh
        self._bol = True

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        try:
            for part in s.splitlines(keepends=True):
                if self._bol:
                    self._fh.write(datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S ') )
                self._fh.write(part)
                self._bol = part.endswith('\n')
            self._fh.flush()
        except Exception:
            pass
        return len(s)

    def flush(self):
        try:
            self._fh.flush()
        except Exception:
            pass

    def reconfigure(self, **_kwargs):
        pass

    def isatty(self):
        return False

    def __getattr__(self, name):
        return getattr(self._fh, name)


def install(name=None):
    if sys.stdout is not None and sys.stderr is not None:
        return None
    try:
        if name is None:
            name = os.path.splitext(os.path.basename(sys.argv[0] or 'python'))[0] or 'python'
        os.makedirs(LOG_DIR, exist_ok=True)
        path = os.path.join(LOG_DIR, f'{name}.log')
        try:
            if os.path.getsize(path) > MAX_BYTES:
                os.replace(path, path + '.1')
        except OSError:
            pass
        stream = _Stamped(open(path, 'a', encoding='utf-8', errors='replace'))
        if sys.stdout is None:
            sys.stdout = stream
        if sys.stderr is None:
            sys.stderr = stream
        return path
    except Exception:
        return None


install()
