"""Run threads and child processes that never hold up quitting."""

from __future__ import annotations

import concurrent.futures
import contextlib
import os
import signal
import subprocess
import threading
from collections.abc import Callable, Iterator

__all__ = []

# How long to wait for a killed process to release its output pipe.
REAP_TIMEOUT = 1.0


def run_detached[T](work: Callable[[], T]) -> concurrent.futures.Future[T]:
    """Start ``work`` on a daemon thread and return its future.

    Not a ThreadPoolExecutor: the interpreter joins an executor's threads as
    it exits, even after ``shutdown(wait=False)``, so quitting would wait out a
    request that is blocked in the network.
    """
    future: concurrent.futures.Future[T] = concurrent.futures.Future()

    def run() -> None:
        try:
            future.set_result(work())
        except BaseException as error:  # Reported to whoever asks for the result.
            future.set_exception(error)

    threading.Thread(target=run, daemon=True).start()
    return future


class Stop:
    """Tells running polls to end, and ends the processes they started.

    The thread that sets it kills them itself. Leaving that to the polling
    thread would orphan them when the program exits right away.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stopped = False
        self._children: set[subprocess.Popen[bytes]] = set()

    def is_set(self) -> bool:
        return self._stopped

    def set(self) -> None:
        """Kill every running child. Start no more."""
        with self._lock:
            self._stopped = True
            for process in self._children:
                _kill(process)

    @contextlib.contextmanager
    def child(self, command: list[str]) -> Iterator[subprocess.Popen[bytes] | None]:
        """Run a command for the length of a block, its output on a pipe.

        Give None if it cannot start, or once stopped. Kill it at the end of
        the block unless it was seen to finish.
        """
        process = self._spawned(command)
        try:
            yield process
        finally:
            if process is not None:
                with self._lock:
                    self._children.discard(process)
                if process.returncode is None:
                    _kill(process)
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        process.communicate(timeout=REAP_TIMEOUT)

    def _spawned(self, command: list[str]) -> subprocess.Popen[bytes] | None:
        """Start a command in its own process group, so that all of it can be killed."""
        with self._lock:  # Nothing may start between set() and its kills.
            if self._stopped:
                return None
            try:
                process = subprocess.Popen(
                    command,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
            except OSError:
                return None
            self._children.add(process)
            return process


# -------------------------------------------------------------------- internals


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Kill a command with every process in its group.

    Spare one already waited for: its ID may belong to another process by now.
    """
    if process.returncode is None:
        with contextlib.suppress(OSError):
            os.killpg(process.pid, signal.SIGKILL)
