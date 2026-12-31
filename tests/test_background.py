"""Threads and child processes that can be abandoned at once."""

import os
import subprocess
import sys
import threading
import time

import pytest

from burn.background import (
    Cancelled,
    child_process,
    future_result,
    process_output,
    run_detached,
)


def soon(seconds=5.0):
    return time.monotonic() + seconds


def cancelled(after=0.0):
    cancel = threading.Event()
    threading.Timer(after, cancel.set).start() if after else cancel.set()
    return cancel


def test_detached_work_reports_its_result_from_another_thread():
    assert run_detached(threading.current_thread).result(5) is not threading.current_thread()


def test_detached_work_reports_its_error():
    with pytest.raises(ZeroDivisionError):
        run_detached(lambda: 1 / 0).result(5)


BLOCKED = """
import time
from burn.background import run_detached
run_detached(lambda: time.sleep(30))
"""


def test_detached_work_does_not_hold_up_the_exit_of_the_process():
    """The interpreter joins an executor's threads as it exits; these it must not."""
    subprocess.run([sys.executable, "-c", BLOCKED], check=True, timeout=10)


def test_waiting_for_a_result_ends_at_the_deadline_or_when_cancelled():
    release = threading.Event()
    blocked = run_detached(lambda: release.wait(30))
    started = time.monotonic()
    with pytest.raises(TimeoutError):
        future_result(blocked, soon(0.1), threading.Event())
    with pytest.raises(Cancelled):
        future_result(blocked, soon(30), cancelled(after=0.1))
    assert time.monotonic() - started < 3
    release.set()
    assert future_result(blocked, soon(), threading.Event()) is True


def test_a_command_that_finishes_is_read_whole():
    with child_process(["sh", "-c", "sleep 0.2; echo hello"]) as process:
        assert process_output(process, soon(), threading.Event()) == b"hello\n"
    assert process.returncode == 0


def test_a_command_that_fails_raises():
    with child_process(["false"]) as process, pytest.raises(subprocess.CalledProcessError):
        process_output(process, soon(), threading.Event())


def test_a_command_that_cannot_start_raises():
    with pytest.raises(OSError), child_process(["/no/such/command"]):
        pass


@pytest.mark.parametrize("script", ["sleep 60", "exec >&-; sleep 60"], ids=["open", "closed"])
def test_a_late_or_cancelled_command_is_killed(script):
    """Even with its output closed, when there is nothing left to read from it."""
    started = time.monotonic()
    with child_process(["sh", "-c", script]) as late, pytest.raises(subprocess.TimeoutExpired):
        process_output(late, soon(0.2), threading.Event())
    with child_process(["sh", "-c", script]) as unwanted, pytest.raises(Cancelled):
        process_output(unwanted, soon(60), cancelled(after=0.2))
    assert time.monotonic() - started < 5
    assert (late.returncode, unwanted.returncode) == (-9, -9)


def test_the_processes_a_command_started_are_killed_too():
    with child_process(["sh", "-c", "sleep 60 & echo $!; wait"]) as process:
        grandchild = int(process.stdout.readline())
        os.kill(grandchild, 0)
    deadline = soon()
    with pytest.raises(ProcessLookupError):
        while time.monotonic() < deadline:
            os.kill(grandchild, 0)
            time.sleep(0.01)


def test_a_command_seen_to_finish_is_not_killed(monkeypatch):
    """Its process ID may belong to another process by now."""
    with child_process(["true"]) as process:
        process_output(process, soon(), threading.Event())
        monkeypatch.setattr(os, "killpg", lambda *args: pytest.fail("killed"))
