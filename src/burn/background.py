"""Slow work that can be abandoned at once: threads, and child processes."""

from __future__ import annotations

import concurrent.futures
import contextlib
import os
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator

__all__ = []

# How often a wait looks at its cancel event.
TICK = 0.05
# How long to wait for a killed process to release its output pipe.
REAP_TIMEOUT = 1.0


class Cancelled(Exception):
    """The caller gave up on this work."""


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


def future_result[T](
    future: concurrent.futures.Future[T], deadline: float, cancel: threading.Event
) -> T:
    """Wait for a result until ``deadline``, a monotonic time.

    Raise TimeoutError past it, and Cancelled once ``cancel`` is set. Neither
    stops the work. It only stops waiting for it.
    """
    while not cancel.is_set():
        left = deadline - time.monotonic()
        concurrent.futures.wait([future], timeout=min(max(left, 0.0), TICK))
        if future.done():
            return future.result()
        if left <= 0:
            raise TimeoutError
    raise Cancelled


@contextlib.contextmanager
def child_process(command: list[str]) -> Iterator[subprocess.Popen[bytes]]:
    """Run a command for the length of a block, its output on a pipe.

    Leaving the block kills it, and every process it started, unless
    :func:`process_output` saw it finish. Raise OSError if it cannot start.
    """
    process = subprocess.Popen(
        command,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        start_new_session=True,  # A process group of its own, to kill as one.
    )
    try:
        yield process
    finally:
        if process.returncode is None:
            with contextlib.suppress(OSError):
                os.killpg(process.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.communicate(timeout=REAP_TIMEOUT)


def process_output(
    process: subprocess.Popen[bytes], deadline: float, cancel: threading.Event
) -> bytes:
    """Wait for a process to finish until ``deadline``, and return what it printed.

    Raise subprocess.TimeoutExpired past the deadline, CalledProcessError if
    the command failed, and Cancelled once ``cancel`` is set.
    """
    while not cancel.is_set():
        left = deadline - time.monotonic()
        try:
            output, _ = process.communicate(timeout=min(max(left, 0.0), TICK))
        except subprocess.TimeoutExpired:
            if left <= 0:
                raise
            continue
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, process.args)
        return output
    raise Cancelled
