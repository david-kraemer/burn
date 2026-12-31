"""The interactive loop and its terminal plumbing."""

import asyncio
import threading
import time

import pytest
from rich.console import Console

from burn.store import MemoryStore, StoredData
from burn.tui import app
from burn.tui.app import _split, console_monitor
from burn.tui.state import View


def test_a_burst_of_input_splits_into_individual_keys():
    assert _split("jk") == ["j", "k"]


def test_an_arrow_escape_stays_whole():
    assert _split("\x1b[A") == ["\x1b[A"]
    assert _split("j\x1b[Bk") == ["j", "\x1b[B", "k"]


def test_a_bare_escape_is_its_own_key():
    assert _split("\x1b") == ["\x1b"]


class Keys:
    """A queue of scripted keypresses, standing in for the terminal."""

    def __init__(self, keys):
        self.queue = asyncio.Queue()
        for key in keys:
            self.queue.put_nowait(key)

    async def __aenter__(self):
        self.loop = asyncio.get_running_loop()
        return self.queue

    async def __aexit__(self, *exc):
        return False


def run(interval=0.01):
    console = Console(width=100, height=30, force_terminal=False, no_color=True)
    console_monitor(View(interval=interval), remote=False, console=console)


@pytest.fixture
def scripted(monkeypatch):
    """Drive the loop from a script of keys, over an empty transcript tree."""
    def drive(keys):
        seen = []
        monkeypatch.setattr(app, "_keyboard", lambda: Keys(keys))
        monkeypatch.setattr(
            MemoryStore, "sync", lambda self, window: seen.append(window) or StoredData(at=1000.0)
        )
        run()
        return seen

    return drive


def test_the_loop_samples_then_quits_on_q(scripted):
    assert scripted(["q"]) == [300]


def test_a_cached_screen_asks_nobody(monkeypatch):
    monkeypatch.setattr("burn.quota.QuotaService.poll", lambda self: pytest.fail("asked"))
    monkeypatch.setattr(app, "_keyboard", lambda: Keys(["q"]))
    monkeypatch.setattr(MemoryStore, "sync", lambda self, window: StoredData(at=1000.0))
    console = Console(width=100, height=30, force_terminal=False, no_color=True)
    console_monitor(View(), console=console, cached=True)


def test_widening_the_window_forces_a_fresh_sample(scripted):
    # A wider window needs files the last sample never opened, so + must not
    # wait out the refresh interval before reading them.
    assert scripted(["+", "q"])[-1] == 600


def test_the_loop_survives_a_key_arriving_before_the_first_sample(scripted):
    assert scripted(["j", "k", "\r", "t", "s", "/", "x", "\r", "h", "?", "q"])


def test_keys_are_taken_while_a_sample_is_out(monkeypatch):
    """Only the opening sample blocks: a first read of a week takes most of a second."""
    keys, taken, answered = Keys(["j", "k"]), [], []
    monkeypatch.setattr(app, "_keyboard", lambda: keys)

    def sync(self, window):
        taken.append(window)
        if len(taken) == 2:
            deadline = time.monotonic() + 3
            while not keys.queue.empty() and time.monotonic() < deadline:
                time.sleep(0.01)
            answered.append(keys.queue.empty())
            keys.loop.call_soon_threadsafe(keys.queue.put_nowait, "q")
        return StoredData(at=1000.0)

    monkeypatch.setattr(MemoryStore, "sync", sync)
    run(interval=0.0)
    assert answered == [True]


def test_the_loop_solves_rates_before_it_draws(monkeypatch):
    """At the first frame, and again when a later sample finds a new epoch."""
    from burn import analysis

    solvers = []
    monkeypatch.setattr(
        analysis, "_solve_rates", lambda: solvers.append(threading.current_thread()) or {}
    )
    epoch = [1]
    monkeypatch.setattr(analysis, "_epoch", lambda: epoch[0])
    draw = app.snapshot_dashboard
    drawn = []

    def drawing(*args):
        drawn.append(len(solvers))
        return draw(*args)

    monkeypatch.setattr(app, "snapshot_dashboard", drawing)
    # "+" forces a second sample; the key after it waits for that sample.
    keys = Keys(["+"])
    monkeypatch.setattr(app, "_keyboard", lambda: keys)

    def sync(self, window):
        if window == 600:
            epoch[0] = 2
            keys.loop.call_soon_threadsafe(keys.loop.call_later, 0.2, keys.queue.put_nowait, "q")
        return StoredData(at=1000.0)

    monkeypatch.setattr(MemoryStore, "sync", sync)
    run(interval=60.0)
    assert drawn[0] == 1, "the first frame must find rates solved"
    assert len(solvers) == 2
    assert all(solver is not threading.main_thread() for solver in solvers)
