"""What the visitors of one server share: its printed output, and the few calculations it can run at the same time.

Every visitor's page runs in a thread of its own, all in one process. contextlib.redirect_stdout replaces the output
of the whole process, so two calculations at the same time would write into each other's logs; capture_output()
captures only what its own thread prints. Turn lets a limited number of calculations run at once; the others wait in
the order in which they came.
"""
import contextlib
import sys
import threading
import time

_lock = threading.RLock()

# ---------------------------------------------------------------- printed output
_captures = {}  # thread id: [(file, pass_on), ...], the innermost capture last
_replaced = []  # [(name in sys, our stand-in, the stream it stands in for)] while anything is captured


class _PerThread:
    """Stands in for sys.stdout or sys.stderr: a thread's text goes to its own capture, all other text to the stream."""

    def __init__(self, stream):
        self._stream = stream

    def write(self, text):
        for file, pass_on in reversed(_captures.get(threading.get_ident(), ())):
            file.write(text)
            if not pass_on:
                return len(text)
        self._stream.write(text)
        return len(text)

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def flush(self):
        if threading.get_ident() not in _captures:
            self._stream.flush()

    def __getattr__(self, name):  # encoding, isatty, fileno, ...
        return getattr(self._stream, name)


@contextlib.contextmanager
def capture_output(file, pass_on=False):
    """Write what this thread prints into file; with pass_on also where it would have gone without this."""
    thread = threading.get_ident()
    with _lock:
        if not _captures:
            _replaced[:] = [(name, _PerThread(getattr(sys, name)), getattr(sys, name)) for name in ("stdout", "stderr")]
            for name, stand_in, _ in _replaced:
                setattr(sys, name, stand_in)
        _captures.setdefault(thread, []).append((file, pass_on))
    try:
        yield file
    finally:
        with _lock:
            _captures[thread].pop()
            if not _captures[thread]:
                del _captures[thread]
            if not _captures:
                for name, stand_in, stream in _replaced:
                    if getattr(sys, name) is stand_in:
                        setattr(sys, name, stream)
                _replaced.clear()


# ---------------------------------------------------------------- calculations at the same time
GRACE = 5.0  # seconds for which the place of someone who stopped waiting is kept
_running = 0
_line = []   # the tickets of all who wait, in order of arrival


class Ticket:
    """A visitor's place in the line. Kept in the session, it survives a click that restarts the page."""
    left = None  # when its page stopped waiting, or None


class Turn:
    """One of the at_once places that the server has for calculations; no limit when at_once is None.

        with Turn(3, ticket, waiting) as turn:
            turn.take()  # waits when all places are taken; does nothing when it holds one already

    While it waits, take() calls waiting(place) every pause seconds, where 1 is next, and waiting(0) when it is over.
    waiting should draw on the page: that is where Streamlit ends the script of a visitor who left or pressed Stop.
    With first=True it goes to the head of the line, for the second half of a calculation that has had its turn.
    """

    def __init__(self, at_once, ticket=None, waiting=lambda place: None, first=False, pause=1.0):
        self.at_once, self.ticket, self.waiting = at_once, ticket or Ticket(), waiting
        self.first, self.pause, self.held = first, pause, False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        global _running
        if self.held:
            with _lock:
                _running -= 1
            self.held = False

    def _place(self):
        """The place in the line; 0 when the turn has come (and is taken)."""
        global _running
        with _lock:
            now = time.monotonic()
            _line[:] = [t for t in _line if t.left is None or t is self.ticket or now - t.left < GRACE]
            if self.ticket not in _line:
                _line.insert(0 if self.first else len(_line), self.ticket)
            self.ticket.left = None
            place, free = _line.index(self.ticket) + 1, max(self.at_once - _running, 0)
            if place > free:
                return place - free
            _line.remove(self.ticket)
            _running += 1
            self.held = True
            return 0

    def take(self):
        if self.at_once is None or self.held:
            return
        place = self._place()
        waited = place > 0
        while place > 0:
            try:
                self.waiting(place)
                time.sleep(self.pause)
            except BaseException:  # Streamlit's own signals are not Exceptions
                self.ticket.left = time.monotonic()
                raise
            place = self._place()
        if waited:
            self.waiting(0)
