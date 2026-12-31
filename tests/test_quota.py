"""When accounts are asked, what is kept, and what is shown in between."""

import concurrent.futures
import dataclasses
import json
import os
import subprocess
import sys
import threading
import time

import pytest

from burn import quota
from burn.agents import AntigravityAccount, QuotaUnavailable
from burn.model import Credits, Quota, Reading, Source, Spend
from burn.quota import QuotaService


def reading(percent, at=None):
    """A reading as of ``at``, by default as of the moment it is asked for."""
    windows = (Quota(name="5h", group="session", used_percent=percent),)
    return lambda cancel=None: Reading(at=time.time() if at is None else at, windows=windows)


class Account:
    """An account with scripted answers: called if it can be, raised if it is an error."""

    timeout = 5.0

    def __init__(self, *answers, source=Source.CLAUDE):
        self.source, self.answers, self.asked = source, list(answers), 0

    def fetch(self, cancel):
        self.asked += 1
        answer = self.answers.pop(0) if self.answers else QuotaUnavailable("nothing to say")
        if isinstance(answer, Exception):
            raise answer
        return answer(cancel) if callable(answer) else answer


def polled(*accounts, settle=5.0):
    """What one new burn process shows."""
    with QuotaService(accounts) as quotas:
        return quotas.poll(settle=settle)


def used(readings, source=Source.CLAUDE):
    return readings[source].windows[0].used_percent


def saved(source=Source.CLAUDE):
    """The record that burn processes share."""
    return json.loads((quota.CACHE_DIR / f"quota-{source}.json").read_text())


def aged(seconds, source=Source.CLAUDE):
    """Let time pass for the shared record."""
    record = saved(source)
    past = {name: record[name] and record[name] - seconds for name in ("at", "retry_at")}
    (quota.CACHE_DIR / f"quota-{source}.json").write_text(json.dumps({**record, **past}))


def delay():
    """Seconds until any process may ask again."""
    return saved()["retry_at"] - time.time()


# ------------------------------------------------------------------- answers


def test_a_settled_poll_shows_every_account_in_order():
    slow = Account(lambda cancel: time.sleep(0.1) or reading(1.0)())
    readings = polled(slow, Account(reading(2.0), source=Source.ANTIGRAVITY))
    assert list(readings) == [Source.CLAUDE, Source.ANTIGRAVITY]
    assert (used(readings), used(readings, Source.ANTIGRAVITY)) == (1.0, 2.0)


def test_accounts_are_asked_at_the_same_time():
    """Each waits for the other to start, so in sequence neither could answer."""
    both = threading.Barrier(2, timeout=5)

    def answer(cancel):
        both.wait()
        return reading(1.0)()

    sources = Source.CLAUDE, Source.ANTIGRAVITY
    assert len(polled(*(Account(answer, source=source) for source in sources))) == 2


def test_the_registered_accounts_are_the_default(monkeypatch):
    monkeypatch.setattr(quota, "ACCOUNTS", (Account(reading(3.0)),))
    with QuotaService() as quotas:
        assert used(quotas.poll(settle=5.0)) == 3.0


def test_the_wait_ends_when_it_is_over_and_a_later_call_has_the_answer():
    release = threading.Event()
    account = Account(lambda cancel: release.wait(5) and reading(3.0)())
    with QuotaService([account]) as quotas:
        started = time.monotonic()
        assert quotas.poll() == {}
        assert time.monotonic() - started < 0.05, "without settle, a poll never waits"
        assert quotas.poll(settle=0.05) == {}
        assert time.monotonic() - started < 2
        release.set()
        assert used(quotas.poll(settle=5.0)) == 3.0
    assert account.asked == 1, "a missed deadline must not start a second request"


def test_without_remote_nobody_is_asked():
    polled(Account(reading(2.0)))
    aged(quota.QUOTA_TTL)
    account = Account(reading(1.0))
    with QuotaService([account], remote=False) as quotas:
        assert quotas.poll(settle=5.0) == {}
        assert used(quotas.cached()) == 2.0, "reading the cache asks nobody"
    assert account.asked == 0


def test_cached_asks_nobody():
    account = Account(reading(1.0))
    with QuotaService([account]) as quotas:
        assert quotas.cached() == {}
    assert account.asked == 0


# --------------------------------------------------------------------- record


def test_a_reading_survives_the_round_trip_to_disk():
    full = Reading(
        at=time.time(),
        windows=(Quota("5h", "session", 1.0, resets_at=5.0, scope="Fable", active=True),),
        spend=Spend(1.0, 2.0),
        credits=Credits(7),
    )
    assert polled(Account(full)) == {Source.CLAUDE: full}
    assert QuotaService([Account()]).cached() == {Source.CLAUDE: full}


def test_a_current_reading_is_not_asked_for_again():
    account = Account(reading(1.0), reading(2.0))
    assert [used(polled(account)) for _ in range(3)] == [1.0] * 3, "by later processes"
    with QuotaService([account]) as quotas:
        for _ in range(3):
            quotas.poll(settle=5.0)
    assert account.asked == 1, "or by later frames"


def test_a_reading_is_asked_for_again_once_it_is_old():
    account = Account(reading(1.0), reading(2.0))
    polled(account)
    aged(quota.QUOTA_TTL)
    assert used(polled(account)) == 2.0


def test_a_reading_is_due_by_its_age_not_by_when_this_process_first_saw_it():
    """A second timer here once let a 100-second-old reading grow to 220."""
    account = Account(reading(1.0), reading(2.0))
    polled(account)
    aged(quota.QUOTA_TTL - 0.3)
    with QuotaService([account]) as quotas:
        assert used(quotas.poll(settle=5.0)) == 1.0
        time.sleep(0.4)
        assert used(quotas.poll(settle=5.0)) == 2.0


def test_another_process_answer_shows_at_the_next_poll():
    refusal = QuotaUnavailable("slow down", retry_after=600.0)  # Longer than a reading lasts.
    with QuotaService([Account(refusal)]) as quotas:
        assert quotas.poll(settle=5.0) == {}
        (quota.CACHE_DIR / "quota-cc.json").unlink()
        polled(Account(reading(6.0)))
        assert used(quotas.poll()) == 6.0


def test_an_old_reading_keeps_its_windows_but_not_its_values():
    """Keep the layout. Do not show old percentages as current values."""
    polled(Account(reading(1.0)))
    assert not QuotaService([Account()]).cached()[Source.CLAUDE].pending
    aged(quota.QUOTA_STALE)
    shown = polled(Account())[Source.CLAUDE]
    assert shown.pending
    assert dataclasses.replace(shown, pending=False) == reading(1.0, at=shown.at)()


@pytest.mark.parametrize("text", [
    "{ not json", "[]", "null", '{"at": 1.0, "windows": [{"bogus": 1}]}',
    '{"at": "soon", "windows": []}', '{"retry_at": "soon"}', '{"at": 1.0}',
])
def test_a_corrupt_record_is_asked_for_again(text):
    quota.CACHE_DIR.mkdir()
    (quota.CACHE_DIR / "quota-cc.json").write_text(text)
    assert QuotaService([Account()]).cached() == {}
    assert used(polled(Account(reading(1.0)))) == 1.0


@pytest.fixture
def clock(monkeypatch):
    """Move the time forward by some seconds."""
    passed, now = [], time.time
    monkeypatch.setattr(time, "time", lambda: now() + sum(passed))
    return passed.append


@pytest.fixture
def unwritable(monkeypatch, tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("this is a file, not the cache directory")
    monkeypatch.setattr(quota, "CACHE_DIR", blocked)


def test_an_unwritable_cache_loses_neither_the_reading_nor_the_interval(unwritable):
    account = Account(reading(1.0), reading(2.0))
    with QuotaService([account]) as quotas:
        assert [used(quotas.poll(settle=5.0)) for _ in range(3)] == [1.0] * 3
    assert account.asked == 1, "every frame would ask"


def test_failures_with_an_unwritable_cache_keep_the_reading_and_double_the_delay(
    unwritable, clock
):
    account = Account(reading(7.0))
    with QuotaService([account]) as quotas:
        assert used(quotas.poll(settle=5.0)) == 7.0
        for asked, wait in enumerate((120, 120, 240, 480, 900, 900), start=2):
            clock(wait - 10)
            assert used(quotas.poll(settle=5.0)) == 7.0
            assert account.asked == asked - 1, f"asked before {wait} seconds had passed"
            clock(11)
            assert used(quotas.poll(settle=5.0)) == 7.0
            assert account.asked == asked


def test_cancelling_with_an_unwritable_cache_keeps_the_reading(unwritable, clock):
    asked = threading.Event()

    def blocked(cancel):
        asked.set()
        cancel.wait(5)
        raise QuotaUnavailable("cancelled")

    quotas = QuotaService([Account(reading(7.0), blocked)])
    quotas.poll(settle=5.0)
    clock(quota.QUOTA_TTL)
    quotas.poll()
    assert asked.wait(5)
    quotas.close()
    assert used(quotas.poll()) == 7.0


def test_a_newer_reading_on_disk_beats_a_longer_delay_in_memory(
    unwritable, clock, monkeypatch, tmp_path
):
    """This service could not save its failure. Another one succeeded since."""
    account = Account(reading(1.0), QuotaUnavailable("slow down", retry_after=800.0))
    with QuotaService([account]) as quotas:
        quotas.poll(settle=5.0)
        clock(quota.QUOTA_TTL)
        assert used(quotas.poll(settle=5.0)) == 1.0
        clock(5)
        monkeypatch.setattr(quota, "CACHE_DIR", tmp_path / "writable")
        polled(Account(reading(6.0)))
        assert used(quotas.poll()) == 6.0


def test_what_is_saved_is_not_also_held_in_memory(unwritable, clock, monkeypatch, tmp_path):
    """Once the cache can be written, deleting it forgets everything."""
    account = Account(reading(1.0), QuotaUnavailable("no"), reading(2.0))
    with QuotaService([account]) as quotas:
        quotas.poll(settle=5.0)  # Held, for want of a cache.
        monkeypatch.setattr(quota, "CACHE_DIR", tmp_path / "writable")
        clock(quota.QUOTA_TTL)
        assert used(quotas.poll(settle=5.0)) == 1.0
        (quota.CACHE_DIR / "quota-cc.json").unlink()
        assert quotas.cached() == {}
        assert used(quotas.poll(settle=5.0)) == 2.0, "the delay is forgotten too"


def test_accounts_keep_separate_records():
    polled(Account(reading(1.0)), Account(source=Source.ANTIGRAVITY))
    assert saved()["at"] and saved(Source.ANTIGRAVITY)["at"] is None


def test_saving_leaves_no_scratch_file():
    polled(Account(reading(1.0)))
    assert {path.name for path in quota.CACHE_DIR.iterdir()} == {"quota-cc.json", "quota-cc.lock"}


# ------------------------------------------------------------------- failures


def test_a_failure_keeps_the_last_reading():
    account = Account(reading(7.0), QuotaUnavailable("network error"))
    polled(account)
    aged(quota.QUOTA_TTL)
    assert used(polled(account)) == 7.0
    assert account.asked == 2


def test_one_accounts_failure_leaves_the_other_alone():
    readings = polled(Account(), Account(reading(2.0), source=Source.ANTIGRAVITY))
    assert list(readings) == [Source.ANTIGRAVITY]


def test_failures_double_the_delay_up_to_the_cap():
    """The delay is in the shared record, so separate processes extend it."""
    account, seen = Account(), []
    for _ in range(5):
        assert polled(account) == {}
        seen.append(delay())
        polled(account)  # During the delay, so this asks nobody.
        aged(quota.MAX_BACKOFF)
    ttl, cap = quota.QUOTA_TTL, quota.MAX_BACKOFF
    assert seen == pytest.approx([ttl, 2 * ttl, 4 * ttl, cap, cap], abs=5)
    assert account.asked == 5


@pytest.mark.parametrize("asked, wait", [(700.0, 700.0), (1.0, 120.0), (999999.0, 900.0)])
def test_the_longer_of_the_two_waits_wins_up_to_the_cap(asked, wait):
    polled(Account(QuotaUnavailable("slow down", retry_after=asked)))
    assert delay() == pytest.approx(wait, abs=5)


def test_a_delay_starts_when_the_request_fails_not_when_it_starts():
    def slow(cancel):
        time.sleep(0.5)
        raise QuotaUnavailable("late")

    polled(Account(slow))
    assert delay() > quota.QUOTA_TTL - 0.3


def test_a_success_ends_the_delays():
    account = Account(*[QuotaUnavailable("no")] * 3, reading(1.0))
    for _ in range(4):
        polled(account)
        aged(quota.MAX_BACKOFF)
    assert saved()["backoff"] == 0.0
    polled(account)
    assert delay() == pytest.approx(quota.QUOTA_TTL, abs=5), "a new failure starts over"


def test_an_account_that_breaks_is_logged_and_backs_off(caplog):
    """A mistake in one account must neither pass unseen nor take the screen down."""
    account = Account(ZeroDivisionError("a bug"), reading(1.0))
    assert polled(account) == {}
    assert "ZeroDivisionError" in caplog.text
    assert polled(account) == {} and account.asked == 1


def test_an_expected_failure_is_not_logged(caplog):
    polled(Account())
    assert caplog.text == ""


def absent(cancel):
    """The answer of an account that this machine does not have."""


def test_an_account_this_machine_lacks_delays_this_service_only(clock):
    account = Account(absent, absent, reading(1.0))
    with QuotaService([account]) as quotas:
        for _ in range(3):
            assert quotas.poll(settle=5.0) == {}
        assert account.asked == 1, "every frame would look for it"
        clock(quota.QUOTA_TTL)
        quotas.poll(settle=5.0)
        assert account.asked == 2
    assert not (quota.CACHE_DIR / "quota-cc.json").exists()
    assert used(polled(account)) == 1.0, "a new process asks at once"


def test_an_account_removed_after_a_reading_is_not_looked_for_every_frame(clock):
    """Its old reading stays on disk, and stays overdue."""
    polled(Account(reading(1.0)))
    clock(quota.QUOTA_TTL)
    account = Account(*[absent] * 5)
    with QuotaService([account]) as quotas:
        for _ in range(3):
            assert used(quotas.poll(settle=5.0)) == 1.0
        assert account.asked == 1
        clock(5)
        (quota.CACHE_DIR / "quota-cc.json").unlink()
        polled(Account(reading(6.0)))
        assert used(quotas.poll()) == 6.0, "another process found it"


# ---------------------------------------------------------- one asker at a time


def test_a_request_in_another_service_blocks_a_second_one():
    asked, release = threading.Event(), threading.Event()

    def slow(cancel):
        asked.set()
        release.wait(5)
        return reading(1.0)()

    second = Account(reading(2.0))
    with QuotaService([Account(slow)]) as first:
        first.poll()
        assert asked.wait(5)
        assert polled(second) == {} and second.asked == 0
        release.set()
        assert used(first.poll(settle=5.0)) == 1.0
    assert used(polled(second)) == 1.0 and second.asked == 0


@pytest.fixture
def held_back(monkeypatch):
    """Hold requests back just as their threads start. List them, to run by hand."""
    waiting = []

    def hold(work):
        waiting.append(work)
        return concurrent.futures.Future()

    monkeypatch.setattr(quota, "run_detached", hold)
    return waiting


def test_a_request_overtaken_by_another_process_is_not_made(held_back):
    """It was due when it was started. By its turn, another process has the answer."""
    account = Account(reading(2.0))
    quotas = QuotaService([account])
    quotas.poll()
    other = QuotaService([Account(reading(1.0))])
    other.poll()
    first, second = held_back
    second()
    first()
    assert account.asked == 0
    assert used(quotas.cached()) == 1.0


def test_a_request_overtaken_by_the_close_is_not_made(held_back, monkeypatch):
    monkeypatch.setattr(quota, "CLOSE_GRACE", 0.0)
    account = Account(reading(1.0))
    quotas = QuotaService([account])
    quotas.poll()
    quotas.close()
    (request,) = held_back
    request()
    assert account.asked == 0


WORKER = """
import os, pathlib, sys, time
from burn import quota
from burn.model import Reading, Source

gate, wanted, outcome = pathlib.Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
quota.CACHE_DIR = gate / "cache"

class Account:
    source, timeout = Source.CLAUDE, 5.0
    def fetch(self, cancel):
        (gate / f"request.{os.getpid()}").write_text("")
        if outcome == "die":
            os._exit(1)
        time.sleep(0.3)  # A real request takes time. The claim must outlast it.
        return Reading(at=time.time())

(gate / f"ready.{os.getpid()}").write_text("")
while len(list(gate.glob("ready.*"))) < wanted:
    time.sleep(0.005)  # Make the processes look at the record together.
with quota.QuotaService([Account()]) as quotas:
    quotas.poll(settle=5.0)
"""


def workers(gate, count, outcome="answer"):
    argv = [sys.executable, "-c", WORKER, str(gate), str(count), outcome]
    running = [subprocess.Popen(argv) for _ in range(count)]
    return [process.wait(30) for process in running]


def test_only_one_of_many_processes_asks(tmp_path):
    assert workers(tmp_path, 6) == [0] * 6
    assert len(list(tmp_path.glob("request.*"))) == 1


def test_a_process_that_dies_while_asking_blocks_nobody(tmp_path, monkeypatch):
    assert workers(tmp_path, 1, "die") == [1]
    monkeypatch.setattr(quota, "CACHE_DIR", tmp_path / "cache")
    assert used(polled(Account(reading(1.0)))) == 1.0


# -------------------------------------------------------------------- closing


def test_a_closed_service_asks_nobody():
    account = Account(reading(1.0))
    quotas = QuotaService([account])
    quotas.close()
    quotas.close()
    assert quotas.poll(settle=5.0) == {} and account.asked == 0


def test_closing_cancels_a_request_and_delays_nobody():
    """Quitting is not a failed request: the next burn must be free to ask at once."""
    asked = threading.Event()

    def blocked(cancel):
        asked.set()
        assert cancel.wait(30)
        raise QuotaUnavailable("cancelled")

    with QuotaService([Account(blocked)]) as quotas:
        quotas.poll()
        assert asked.wait(5)
        started = time.monotonic()
    assert time.monotonic() - started < 0.5
    assert not (quota.CACHE_DIR / "quota-cc.json").exists()
    assert used(polled(Account(reading(1.0)))) == 1.0


def test_closing_does_not_wait_for_an_account_that_ignores_it():
    asked, release = threading.Event(), threading.Event()
    quotas = QuotaService([Account(lambda cancel: asked.set() or release.wait(30))])
    quotas.poll()
    assert asked.wait(5)
    started = time.monotonic()
    quotas.close()
    assert time.monotonic() - started < quota.CLOSE_GRACE + 1
    started = time.monotonic()
    quotas.poll(settle=5.0)
    assert time.monotonic() - started < 1, "nor does a later poll"
    release.set()


HANGING_AGY = """#!/bin/sh
sleep 60 &
echo "$$ $!" > "$AGY_DIR/$1.tmp"
mv "$AGY_DIR/$1.tmp" "$AGY_DIR/$1.pids"
wait
"""


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def test_closing_kills_agy_and_its_children(monkeypatch, tmp_path):
    (tmp_path / "agy").write_text(HANGING_AGY)
    (tmp_path / "agy").chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("AGY_DIR", str(tmp_path))
    quotas = QuotaService([AntigravityAccount()])
    quotas.poll()
    deadline = time.monotonic() + 5
    while len(files := list(tmp_path.glob("*.pids"))) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    running = [int(pid) for file in files for pid in file.read_text().split()]
    assert len(running) == 4 and all(map(alive, running))
    started = time.monotonic()
    quotas.close()
    assert time.monotonic() - started < 0.8
    while any(map(alive, running)) and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not any(map(alive, running))


def test_the_cache_can_be_read_while_it_is_saved(monkeypatch):
    """A reader sees the old record or the new one, never part of one."""
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    account = Account(*(reading(float(n)) for n in range(200)))
    polled(account)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        asking = pool.submit(lambda: [polled(account) for _ in range(150)])
        while not asking.done():
            assert QuotaService([account]).cached()
        asking.result()
    assert account.asked == 151
