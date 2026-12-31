"""The interactive loop and its terminal plumbing."""

import contextlib
import fcntl
import os
import pty
import queue
import select
import signal
import struct
import subprocess
import sys
import termios
import threading
import time

import pytest
from rich.console import Console

from burn.store import MemoryStore, read_batch
from burn.tui import app
from burn.tui.app import Inbox, _split, console_monitor
from burn.tui.state import View


def test_a_burst_of_input_splits_into_individual_keys():
    assert _split("jk") == ["j", "k"]


def test_an_arrow_escape_stays_whole():
    assert _split("\x1b[A") == ["\x1b[A"]
    assert _split("j\x1b[Bk") == ["j", "\x1b[B", "k"]


def test_a_bare_escape_is_its_own_key():
    assert _split("\x1b") == ["\x1b"]


# ----------------------------------------------------------------------- inbox


@pytest.fixture
def typed():
    """An inbox, and the end of a pipe that stands in for its keyboard."""
    keyboard, typist = os.pipe()
    inbox = Inbox(keyboard)
    yield inbox, typist
    inbox.close()
    for fd in (keyboard, typist):
        with contextlib.suppress(OSError):
            os.close(fd)


def test_keys_arrive_in_order(typed):
    inbox, typist = typed
    os.write(typist, b"j\x1b[Bk")
    assert inbox.wait(5) == ["j", "\x1b[B", "k"]


def test_a_character_split_across_reads_is_one_key(typed):
    inbox, typist = typed
    first, rest = "é".encode()[:1], "é".encode()[1:]
    os.write(typist, first)
    assert inbox.wait(5) == []
    os.write(typist, rest)
    assert inbox.wait(5) == ["é"]


def test_a_wait_ends_at_its_timeout(typed):
    inbox, _ = typed
    started = time.monotonic()
    assert inbox.wait(0.02) == []
    assert time.monotonic() - started < 2


def test_another_thread_can_end_a_wait(typed):
    inbox, _ = typed
    threading.Timer(0.05, inbox.wake).start()
    started = time.monotonic()
    assert inbox.wait(10) == []
    assert time.monotonic() - started < 5


def test_many_wakes_end_one_wait(typed):
    inbox, _ = typed
    for _ in range(5):
        inbox.wake()
    inbox.wait(5)
    started = time.monotonic()
    inbox.wait(0.05)
    assert time.monotonic() - started >= 0.04, "the wakes were not used up together"


def test_waking_a_closed_inbox_is_harmless(typed):
    """A read can outlive the screen that started it."""
    inbox, _ = typed
    inbox.close()
    inbox.wake()


def test_a_keyboard_that_goes_away_does_not_spin(typed):
    inbox, typist = typed
    os.close(typist)
    assert inbox.wait(5) == []
    started = time.monotonic()
    inbox.wait(0.05)
    assert time.monotonic() - started >= 0.04


# ------------------------------------------------------------------------ loop


class Keys:
    """An inbox of scripted keypresses, one to a wait."""

    def __init__(self, keys=()):
        self.queue = queue.SimpleQueue()
        for key in keys:
            self.press(key)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def press(self, key):
        self.queue.put([key])

    def wake(self):
        self.queue.put([])

    def wait(self, timeout):
        try:
            # A loop that waits forever would hang the tests; ten seconds fails them.
            return self.queue.get(timeout=10 if timeout is None else timeout)
        except queue.Empty:
            assert timeout is not None, "the loop slept with nothing to wake it"
            return []


def console():
    return Console(width=100, height=30, force_terminal=False, no_color=True)


@pytest.fixture
def scripted(monkeypatch):
    """Drive the loop from scripted keys over no transcripts. List the windows it reads."""
    monkeypatch.setattr("burn.store.HARNESSES", ())

    def drive(*keys, **view):
        planned = []
        plan_read = MemoryStore.plan_read
        monkeypatch.setattr(
            MemoryStore, "plan_read",
            lambda self, window: planned.append(window) or plan_read(self, window),
        )
        monkeypatch.setattr(app, "_inbox", lambda: Keys(keys))
        console_monitor(View(**{"interval": 60.0, **view}), remote=False, console=console())
        return planned

    return drive


def test_the_loop_samples_then_quits_on_q(scripted):
    assert scripted("q") == [300]


def test_the_loop_reads_again_at_each_interval(monkeypatch):
    monkeypatch.setattr("burn.store.HARNESSES", ())
    keys, reads = Keys(), []

    def counted(plan):
        reads.append(plan)
        if len(reads) == 3:
            keys.press("q")
        return read_batch(plan)

    monkeypatch.setattr(app, "read_batch", counted)
    monkeypatch.setattr(app, "_inbox", lambda: keys)
    console_monitor(View(interval=0.01), remote=False, console=console())
    assert len(reads) >= 3


def test_widening_the_window_reads_at_once(scripted):
    # A wider window needs files the last sample never opened, so + must not
    # wait out the refresh interval before reading them.
    assert scripted("+", "j", "q") == [300, 600]


def test_a_window_changed_during_a_read_is_read_next(monkeypatch):
    """The read in flight was planned for the old window. Finishing it settles nothing."""
    monkeypatch.setattr("burn.store.HARNESSES", ())
    keys, planned, release = Keys(["+"]), [], threading.Event()

    def held(plan):
        planned.append(plan.span / 60)
        if len(planned) == 1:
            keys.press("+")
            threading.Timer(0.1, release.set).start()
            release.wait(5)
        else:
            keys.press("q")
        return read_batch(plan)

    monkeypatch.setattr(app, "read_batch", held)
    monkeypatch.setattr(app, "_inbox", lambda: keys)
    console_monitor(View(interval=60.0), remote=False, console=console())
    assert planned == [600, 1200]


def test_a_paused_screen_reads_nothing(scripted):
    assert scripted(" ", "+", "j", "q") == [300]


def test_a_window_changed_while_paused_is_read_on_resuming(scripted):
    assert scripted(" ", "+", " ", "j", "q") == [300, 600]


def test_the_loop_survives_keys_arriving_before_the_first_sample(scripted):
    assert scripted("j", "k", "\r", "t", "s", "/", "x", "\r", "h", "?", "q")


def test_a_read_in_flight_does_not_block_the_quit_key(monkeypatch):
    """Only the opening sample blocks. After that, a key always wins."""
    monkeypatch.setattr("burn.store.HARNESSES", ())
    keys, release = Keys(), threading.Event()

    def stuck(plan):
        keys.press("q")
        release.wait(30)
        return read_batch(plan)

    monkeypatch.setattr(app, "read_batch", stuck)
    monkeypatch.setattr(app, "_inbox", lambda: keys)
    started = time.monotonic()
    console_monitor(View(interval=0.0), remote=False, console=console())
    assert time.monotonic() - started < 3
    release.set()


def test_only_the_loop_touches_the_store(monkeypatch):
    """The reading thread gets a plan and gives back a batch."""
    monkeypatch.setattr("burn.store.HARNESSES", ())
    owners, readers, keys = set(), set(), Keys()
    for name in ("plan_read", "apply"):
        method = getattr(MemoryStore, name)
        monkeypatch.setattr(
            MemoryStore, name,
            lambda self, arg, method=method: owners.add(threading.current_thread())
            or method(self, arg),
        )

    def reading(plan):
        readers.add(threading.current_thread())
        if len(readers) == 2:
            keys.press("q")
        return read_batch(plan)

    monkeypatch.setattr(app, "read_batch", reading)
    monkeypatch.setattr(app, "_inbox", lambda: keys)
    console_monitor(View(interval=0.0), remote=False, console=console())
    assert owners == {threading.main_thread()}
    assert readers and threading.main_thread() not in readers


def test_the_loop_solves_rates_before_it_draws(monkeypatch):
    """At the first frame, and off the drawing thread when a later read finds a new epoch."""
    from burn import analysis

    monkeypatch.setattr("burn.store.HARNESSES", ())
    solvers, drawn, epoch, keys = [], [], [1], Keys(["+"])
    monkeypatch.setattr(
        analysis, "_solve_rates", lambda: solvers.append(threading.current_thread()) or {}
    )
    monkeypatch.setattr(analysis, "_epoch", lambda: epoch[0])
    draw = app.snapshot_dashboard
    monkeypatch.setattr(
        app, "snapshot_dashboard", lambda *args: drawn.append(len(solvers)) or draw(*args)
    )

    def next_epoch(plan):
        epoch[0] = 2
        threading.Timer(0.2, keys.press, "q").start()
        return read_batch(plan)

    monkeypatch.setattr(app, "read_batch", next_epoch)
    monkeypatch.setattr(app, "_inbox", lambda: keys)
    console_monitor(View(interval=60.0), remote=False, console=console())
    assert drawn[0] == 1, "the first frame must find rates solved"
    assert len(solvers) == 2 and solvers[1] is not threading.main_thread()


# ------------------------------------------------------------- a real terminal

HANGING_AGY = """#!/bin/sh
echo $$ >> "$HOME/agy.pids"
exec sleep 60
"""


class Terminal:
    """``burn`` on a terminal of its own, over an empty home, with an ``agy`` that hangs."""

    def __init__(self, home):
        (home / "bin").mkdir()
        (home / "bin" / "agy").write_text(HANGING_AGY)
        (home / "bin" / "agy").chmod(0o755)
        self.pids = home / "agy.pids"
        self.master, self.slave = pty.openpty()
        fcntl.ioctl(self.slave, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 120, 0, 0))
        self.before = termios.tcgetattr(self.slave)
        self.process = subprocess.Popen(
            [sys.executable, "-m", "burn"], start_new_session=True,
            stdin=self.slave, stdout=self.slave, stderr=self.slave,
            env={
                **os.environ, "HOME": str(home), "TERM": "xterm-256color",
                "PATH": f"{home / 'bin'}:{os.environ['PATH']}",
                # Names no file, so there is no token and no request.
                "BURN_CLAUDE_CREDENTIALS": str(home / "none"),
            },
        )
        self.shown = b""

    def read_until(self, wanted, seconds=15):
        deadline = time.monotonic() + seconds
        while wanted not in self.shown:
            assert time.monotonic() < deadline, self.shown[-2000:]
            if select.select([self.master], [], [], 0.1)[0]:
                self.shown += os.read(self.master, 65536)

    def exit(self, seconds=10):
        """Its exit status, still reading what it prints so that it cannot block."""
        deadline = time.monotonic() + seconds
        while self.process.poll() is None and time.monotonic() < deadline:
            if select.select([self.master], [], [], 0.05)[0]:
                self.shown += os.read(self.master, 65536)
        return self.process.poll()


@pytest.fixture
def terminal(tmp_path):
    opened = Terminal(tmp_path)
    yield opened
    if opened.process.poll() is None:
        os.killpg(opened.process.pid, signal.SIGKILL)
        opened.process.wait()
    os.close(opened.master)
    os.close(opened.slave)


@pytest.mark.parametrize("leave", ["q", "interrupt"])
def test_quitting_is_immediate_and_clean_while_agy_hangs(terminal, leave):
    terminal.read_until(b"\x1b[?1049h")  # the alternate screen
    terminal.read_until(b"Quit")
    deadline = time.monotonic() + 5
    while not (terminal.pids.exists() and len(terminal.pids.read_text().split()) == 2):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    started = time.monotonic()
    if leave == "q":
        os.write(terminal.master, b"q")
    else:
        terminal.process.send_signal(signal.SIGINT)
    assert terminal.exit() == 0
    assert time.monotonic() - started < 2
    assert b"\x1b[?1049l" in terminal.shown and b"Traceback" not in terminal.shown
    assert termios.tcgetattr(terminal.slave) == terminal.before
    for pid in map(int, terminal.pids.read_text().split()):
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
