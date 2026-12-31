"""Run the interactive loop.

One thread owns the view, the store and the screen. Reading a few hundred
transcripts takes long enough to feel, so a second thread reads them from a plan
and hands back a batch, which the loop applies. It waits for a keypress, a
finished read or the next tick, whichever is first, so a key is served while a
read is still in flight. Every keypress replaces the view outright.
"""

from __future__ import annotations

import codecs
import concurrent.futures
import contextlib
import os
import selectors
import socket
import sys
import termios
import time
import tty
from collections.abc import Iterator

from rich.console import Console
from rich.live import Live

from ..adapters import QUOTA_ADAPTERS
from ..analysis import rates_warm
from ..api import snapshot_sampled
from ..background import run_detached
from ..quota import QuotaService
from ..store import MemoryStore, ReadBatch, ReadPlan, read_batch
from .dashboard import snapshot_dashboard
from .keys import key_apply
from .state import View, view_rows

__all__ = ["console_monitor"]

CSI = "\x1b["


def console_monitor(view: View, remote: bool = True, console: Console | None = None) -> None:
    """Redraw on a timer or after a keypress, until the quit key."""
    console = Console() if console is None else console
    store = MemoryStore()
    with _inbox() as inbox, QuotaService(QUOTA_ADAPTERS, remote=remote) as quotas:
        # Sample before the alternate screen so the first frame isn't empty.
        # Do not wait for quota data. Use the cached window shape for meter
        # height. Add the values after the request completes.
        snapshot = snapshot_sampled(store, quotas, view.window)
        with Live(console=console, screen=True, auto_refresh=False) as live:
            reading: concurrent.futures.Future[ReadBatch] | None = None
            planned = view.window
            due = time.monotonic() + view.interval
            while True:
                frame = snapshot_dashboard(snapshot, view, console.size.height)
                live.update(frame, refresh=True)
                now = time.monotonic()
                # A new window is due at once: a wider one needs older files.
                expired = now >= due or view.window != planned
                if reading is None and not view.paused and expired:
                    planned = view.window
                    reading = _reading(store.plan_read(planned), inbox)

                # Wait on the clock only when no other event can wake us.
                # A running read wakes us when it completes.
                idle = view.paused or reading is not None
                keys = inbox.wait(None if idle else max(0.0, due - now))
                if reading is not None and reading.done():
                    snapshot = store.apply(reading.result()).snapshot(quotas.poll())
                    reading = None
                    due = time.monotonic() + view.interval
                for key in keys:
                    updated = key_apply(key, view, view_rows(view, snapshot))
                    if updated is None:
                        return
                    view = updated


# -------------------------------------------------------------------- internals


class Inbox:
    """Wait for keypresses, or for another thread to call :meth:`wake`."""

    def __init__(self, terminal: int | None) -> None:
        # A socket pair, not a pipe: a read that outlives the screen then wakes a
        # closed socket, not whichever file has since taken the descriptor.
        self._bell, self._ringer = socket.socketpair()
        self._ringer.setblocking(False)
        self._terminal = terminal
        self._selector = selectors.DefaultSelector()
        self._selector.register(self._bell, selectors.EVENT_READ)
        if terminal is not None:
            self._selector.register(terminal, selectors.EVENT_READ)
        # Holds a multi-byte UTF-8 char across reads instead of mojibaking it.
        self._decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def wait(self, timeout: float | None) -> list[str]:
        """The keys pressed, or none at a wake-up or after ``timeout`` seconds."""
        ready = [key.fileobj for key, _ in self._selector.select(timeout)]
        if self._bell in ready:
            self._bell.recv(1024)
        return self._keys() if self._terminal in ready else []

    def wake(self) -> None:
        """End the current wait, or the next one. Safe from any thread."""
        with contextlib.suppress(OSError):  # Already ringing, or already closed.
            self._ringer.send(b"\0")

    def close(self) -> None:
        self._selector.close()
        self._bell.close()
        self._ringer.close()

    def _keys(self) -> list[str]:
        try:
            data = os.read(self._terminal, 1024)
        except OSError:
            data = b""
        if not data:  # The terminal is gone, and would read as ready forever.
            self._selector.unregister(self._terminal)
        return _split(self._decoder.decode(data))


@contextlib.contextmanager
def _inbox() -> Iterator[Inbox]:
    """Listen to the keyboard, unbuffered, or to nothing if stdin is no terminal."""
    fd = sys.stdin.fileno() if sys.stdin.isatty() else None
    saved = None if fd is None else termios.tcgetattr(fd)
    inbox = Inbox(fd)
    try:
        if fd is not None:
            tty.setcbreak(fd)
        yield inbox
    finally:
        if fd is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
        inbox.close()


def _reading(plan: ReadPlan, inbox: Inbox) -> concurrent.futures.Future[ReadBatch]:
    """Carry out a plan on another thread, then wake the loop."""

    def work() -> ReadBatch:
        batch = read_batch(plan)
        rates_warm()  # Here, so that drawing never scans the transcripts.
        return batch

    reading = run_detached(work)
    reading.add_done_callback(lambda _: inbox.wake())
    return reading


def _split(data: str) -> list[str]:
    """Read one burst of input and keep arrow escapes intact."""
    found, at = [], 0
    while at < len(data):
        if data[at : at + 2] == CSI:
            found.append(data[at : at + 3])
            at += 3
        else:
            found.append(data[at])
            at += 1
    return found
