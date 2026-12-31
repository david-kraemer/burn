"""Threads and child processes that never hold up quitting."""

import os
import threading
import time

import pytest

from burn.background import Stop, run_detached


def test_detached_work_reports_its_result_from_another_thread():
    assert run_detached(threading.current_thread).result(5) is not threading.current_thread()


def test_detached_work_reports_its_error():
    with pytest.raises(ZeroDivisionError):
        run_detached(lambda: 1 / 0).result(5)


def test_a_command_that_finishes_is_read_whole():
    with Stop().child(["echo", "hello"]) as process:
        assert process.communicate(timeout=5) == (b"hello\n", None)
    assert process.returncode == 0


def test_a_command_that_cannot_start_is_none():
    with Stop().child(["/no/such/command"]) as process:
        assert process is None


@pytest.mark.parametrize("script", ["sleep 60", "exec >&-; sleep 60"], ids=["open", "closed"])
def test_leaving_the_block_kills_what_still_runs(script):
    """Even with its output closed, when there is nothing left to read from it."""
    started = time.monotonic()
    with Stop().child(["sh", "-c", script]) as process:
        pass
    assert time.monotonic() - started < 5
    assert process.returncode == -9


def test_a_command_already_waited_for_is_not_signalled(monkeypatch):
    """Its process ID may have been given to another process."""
    stop, killed = Stop(), []
    monkeypatch.setattr(os, "killpg", lambda *args: killed.append(args))
    with stop.child(["true"]) as process:
        process.communicate(timeout=5)
        stop.set()
    assert killed == []


def test_nothing_starts_after_the_stop():
    stop = Stop()
    stop.set()
    with stop.child(["echo"]) as process:
        assert process is None
