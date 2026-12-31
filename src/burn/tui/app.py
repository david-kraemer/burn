"""Run the interactive loop.

Sampling reads a few hundred files. That takes long enough to feel, so it
runs as a task, not inline. Keystrokes are served by the event loop while
a sample is still in flight, and the screen never freezes mid-read. This
loop is the view's only owner. Every keypress replaces the view outright,
so there is no state to synchronise.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import functools
import os
import sys
import termios
import time
import tty
from collections.abc import AsyncIterator

from rich.console import Console
from rich.live import Live

from ..api import snapshot_sampled
from ..model import Snapshot
from ..quota import QuotaService
from ..store import MemoryStore
from .dashboard import snapshot_dashboard
from .keys import key_apply
from .state import View, view_rows

__all__ = ["console_monitor"]

CSI = "\x1b["


def console_monitor(
    view: View, remote: bool = True, console: Console | None = None, *, cached: bool = False
) -> None:
    """Redraw on a timer or after a keypress, until the quit key.

    With ``cached``, show the quota data other processes save, and request none.
    """
    asyncio.run(_monitor(view, remote, Console() if console is None else console, cached))


# -------------------------------------------------------------------- internals


async def _monitor(view: View, remote: bool, console: Console, cached: bool) -> None:
    sampled = functools.partial(
        snapshot_sampled, MemoryStore(), QuotaService(remote=remote), cached=cached
    )
    async with _keyboard() as pressed:
        # Sample before the alternate screen so the first frame isn't empty.
        # Do not wait for quota data. Use the cached window shape for meter
        # height. Add the values after the request completes.
        snapshot = await asyncio.to_thread(sampled, view.window)
        with Live(console=console, screen=True, auto_refresh=False) as live:
            sampling: asyncio.Task[Snapshot] | None = None
            waiting: asyncio.Task[str] | None = None
            due = time.monotonic() + view.interval
            resample_now = False
            try:
                while True:
                    frame = snapshot_dashboard(snapshot, view, console.size.height)
                    live.update(frame, refresh=True)
                    now = time.monotonic()
                    if sampling is None and not view.paused and (resample_now or now >= due):
                        sampling = asyncio.create_task(asyncio.to_thread(sampled, view.window))
                        resample_now = False
                    if waiting is None:
                        waiting = asyncio.create_task(pressed.get())

                    # Wait on the clock only when no other event can wake us.
                    # A running sample wakes us when it completes.
                    pending = {waiting} if sampling is None else {waiting, sampling}
                    idle = view.paused or sampling is not None
                    done, _ = await asyncio.wait(
                        pending,
                        timeout=None if idle else max(0.0, due - now),
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if sampling in done:
                        snapshot = sampling.result()
                        sampling = None
                        due = time.monotonic() + view.interval
                    if waiting in done:
                        key = waiting.result()
                        waiting = None
                        updated = key_apply(key, view, view_rows(view, snapshot))
                        if updated is None:
                            return
                        if updated.window != view.window:
                            # A widen needs older files. `due` alone can't
                            # carry this: an in-flight sample's completion
                            # resets it before the new window is read. This
                            # flag survives that reset.
                            resample_now = True
                        view = updated
            finally:
                for task in (sampling, waiting):
                    if task is not None:
                        task.cancel()


@contextlib.asynccontextmanager
async def _keyboard() -> AsyncIterator[asyncio.Queue[str]]:
    """Return queued keypresses, or none when stdin is not a terminal."""
    queue: asyncio.Queue[str] = asyncio.Queue()
    if not sys.stdin.isatty():
        yield queue
        return

    fd = sys.stdin.fileno()
    saved = termios.tcgetattr(fd)
    loop = asyncio.get_running_loop()
    # Holds a multi-byte UTF-8 char across reads instead of mojibaking it.
    decoder = codecs.getincrementaldecoder("utf-8")("replace")

    def readable() -> None:
        try:
            data = os.read(fd, 1024)
        except OSError:
            return
        for key in _split(decoder.decode(data)):
            queue.put_nowait(key)

    try:
        tty.setcbreak(fd)
        loop.add_reader(fd, readable)
        yield queue
    finally:
        loop.remove_reader(fd)
        termios.tcsetattr(fd, termios.TCSADRAIN, saved)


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
