"""When accounts are asked, what is kept, and what is shown in between."""

import subprocess
import sys
import threading
import time

import pytest

from burn import quota
from burn.agents import QuotaUnavailable
from burn.model import Credits, Quota, Reading, Source, Spend
from burn.quota import QuotaService


class Account:
    """An account with scripted answers: a percentage, None, or an error to raise."""

    timeout = 5.0

    def __init__(self, *answers, source=Source.CLAUDE):
        self.source, self.answers, self.asked = source, list(answers), 0

    def fetch(self):
        self.asked += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return None if answer is None else reading(answer)


def reading(percent):
    return Reading(at=time.time(), windows=(Quota("5h", "session", percent),))


def shown(service, settle=5.0):
    """The percentage a service shows for Claude at its next frame."""
    service.poll()
    found = service.readings(settle=settle).get(Source.CLAUDE)
    return found and found.windows[0].used_percent


@pytest.fixture
def clock(monkeypatch):
    """Move the time forward by some seconds."""
    passed, now = [], time.time
    monkeypatch.setattr(time, "time", lambda: now() + sum(passed))
    return passed.append


@pytest.fixture
def unwritable(monkeypatch, tmp_path):
    (tmp_path / "blocked").write_text("a file, not the cache directory")
    monkeypatch.setattr(quota, "CACHE_DIR", tmp_path / "blocked")


REFUSED = QuotaUnavailable("no")

# ------------------------------------------------------------------- answers


def test_accounts_are_asked_together_and_shown_in_order(monkeypatch):
    """Each waits for the other to start, so in sequence neither could answer."""
    both = threading.Barrier(2, timeout=5)
    accounts = [Account(1.0), Account(2.0, source=Source.ANTIGRAVITY)]
    for account in accounts:
        fetch = account.fetch
        monkeypatch.setattr(account, "fetch", lambda fetch=fetch: both.wait() >= 0 and fetch())
    monkeypatch.setattr(quota, "ACCOUNTS", accounts)
    service = QuotaService()
    service.poll()
    assert list(service.readings(settle=5.0)) == [Source.CLAUDE, Source.ANTIGRAVITY]


def test_a_late_answer_shows_at_a_later_frame(monkeypatch, unwritable):
    """With no lock to rely on, so that only the service itself prevents a second request."""
    account, release = Account(3.0), threading.Event()
    fetch = account.fetch
    monkeypatch.setattr(account, "fetch", lambda: release.wait(5) and fetch())
    service = QuotaService([account])
    started = time.monotonic()
    assert shown(service, settle=0.0) is None and shown(service, settle=0.05) is None
    assert time.monotonic() - started < 1
    release.set()
    assert shown(service) == 3.0
    assert account.asked == 1, "a missed deadline must not start a second request"


def test_without_remote_nobody_is_asked():
    account = Account(1.0)
    assert shown(QuotaService([account], remote=False)) is None
    assert account.asked == 0


def test_cached_readings_take_no_request_no_lock_and_no_wait(clock, monkeypatch):
    account = Account(4.0)
    assert QuotaService([account]).cached() == {}
    assert shown(QuotaService([account])) == 4.0

    def refuse(*args, **kwargs):
        pytest.fail("cached() only reads the saved record")

    monkeypatch.setattr(threading, "Thread", refuse)
    monkeypatch.setattr(subprocess, "Popen", refuse)
    monkeypatch.setattr("fcntl.flock", refuse)
    later = QuotaService([account])
    assert later.cached()[Source.CLAUDE].windows[0].used_percent == 4.0
    clock(quota.QUOTA_STALE)  # Long overdue, and still nobody is asked.
    assert later.cached()[Source.CLAUDE].pending
    assert QuotaService([account], remote=False).cached() == {}
    assert account.asked == 1


def test_a_wait_without_end_ends_with_the_request():
    assert shown(QuotaService([Account(1.0)]), settle=float("inf")) == 1.0


# --------------------------------------------------------------------- record


def test_a_reading_survives_the_round_trip_to_disk(monkeypatch):
    full = Reading(
        at=time.time(),
        windows=(Quota("5h", "session", 1.0, resets_at=5.0, scope="Fable", active=True),),
        spend=Spend(1.0, 2.0),
        credits=Credits(7),
    )
    account = Account()
    monkeypatch.setattr(account, "fetch", lambda: full)
    assert shown(QuotaService([account])) == 1.0
    later = QuotaService([Account()])
    later.poll()
    assert later.readings() == {Source.CLAUDE: full}


def test_a_reading_is_asked_for_again_once_it_is_old(clock):
    """By its own age, not from when this process first saw it."""
    account = Account(1.0, 2.0)
    assert shown(QuotaService([account])) == 1.0
    clock(quota.QUOTA_TTL - 10)
    later = QuotaService([account])
    assert shown(later) == 1.0 and account.asked == 1
    clock(11)
    assert shown(later) == 2.0


def test_an_old_reading_keeps_its_windows_but_not_its_values(clock):
    """Keep the layout. Do not show old percentages as current values."""
    service = QuotaService([Account(1.0, REFUSED)])
    assert shown(service) == 1.0
    clock(quota.QUOTA_STALE)
    assert shown(service) == 1.0
    assert service.readings()[Source.CLAUDE].pending


@pytest.mark.parametrize("text", [
    "{ not json", "[]", "null", "{}", '{"reading": {"at": 1.0}}',
    '{"written_at": "soon", "due_at": 0, "backoff": 0, "reading": null}',
    '{"written_at": 1, "due_at": null, "backoff": 0, "reading": null}',
])
def test_a_corrupt_record_is_asked_for_again(text):
    quota.CACHE_DIR.mkdir()
    (quota.CACHE_DIR / "quota-cc.json").write_text(text)
    assert shown(QuotaService([Account(1.0)])) == 1.0


def test_the_later_of_two_services_records_counts(clock):
    """One was refused, and would wait longer than a new reading lasts."""
    service = QuotaService([Account(1.0, QuotaUnavailable("slow down", retry_after=800.0))])
    assert shown(service) == 1.0
    clock(quota.QUOTA_TTL)
    assert shown(service) == 1.0
    clock(quota.QUOTA_TTL)
    (quota.CACHE_DIR / "quota-cc.json").unlink()
    assert shown(QuotaService([Account(6.0)])) == 6.0
    assert shown(service) == 6.0


# ------------------------------------------------------------------- failures


def assert_delays(account, service):
    """Check that each failure doubles the delay, up to the cap."""

    def check(clock):
        for asked, delay in enumerate((120, 120, 240, 480, 900, 900), start=1):
            assert shown(service()) == 7.0 and account.asked == asked
            clock(delay - 10)
            assert shown(service()) == 7.0
            assert account.asked == asked, f"asked before {delay} seconds had passed"
            clock(11)

    return check


def test_failures_double_the_delay_for_every_process(clock):
    account = Account(7.0, *[REFUSED] * 5)
    assert_delays(account, lambda: QuotaService([account]))(clock)


def test_an_unwritable_cache_changes_nothing_for_one_process(clock, unwritable):
    account = Account(7.0, *[REFUSED] * 5)
    service = QuotaService([account])
    assert_delays(account, lambda: service)(clock)


@pytest.mark.parametrize("asked, wait", [(700.0, 700.0), (1.0, 120.0), (999999.0, 900.0)])
def test_the_longer_of_the_two_waits_wins_up_to_the_cap(clock, asked, wait):
    service = QuotaService([Account(QuotaUnavailable("slow down", retry_after=asked), 1.0)])
    assert shown(service) is None
    clock(wait - 10)
    assert shown(service) is None
    clock(11)
    assert shown(service) == 1.0


def test_an_account_that_breaks_is_logged_and_backs_off(caplog):
    """A mistake in one account must neither pass unseen nor take the screen down."""
    account = Account(ZeroDivisionError("a bug"), 1.0)
    service = QuotaService([account])
    assert shown(service) is None and shown(service) is None
    assert "ZeroDivisionError" in caplog.text and account.asked == 1


def test_an_account_this_machine_lacks_delays_this_process_only(clock):
    account = Account(None, None, 1.0)
    service = QuotaService([account])
    assert shown(service) is None and shown(service) is None
    assert account.asked == 1, "every frame would look for it"
    clock(quota.QUOTA_TTL)
    assert shown(service) is None and account.asked == 2
    assert shown(QuotaService([account])) == 1.0, "a new process asks at once"


# ------------------------------------------------------------------ processes

WORKER = """
import os, pathlib, sys, time
from burn import quota
from burn.model import Reading, Source

gate, wanted, seconds, settle = pathlib.Path(sys.argv[1]), *map(float, sys.argv[2:])
quota.CACHE_DIR = gate

class Account:
    source, timeout = Source.CLAUDE, 5.0
    def fetch(self):
        (gate / f"request.{os.getpid()}").write_text("")
        time.sleep(seconds)
        return Reading(at=time.time())

(gate / f"ready.{os.getpid()}").write_text("")
while len(list(gate.glob("ready.*"))) < wanted:
    time.sleep(0.005)  # Make the processes look at the record together.
service = quota.QuotaService([Account()])
service.poll()
service.readings(settle=settle)
"""


def workers(gate, count, seconds, settle):
    argv = [sys.executable, "-c", WORKER, *map(str, (gate, count, seconds, settle))]
    running = [subprocess.Popen(argv) for _ in range(count)]
    assert [process.wait(10) for process in running] == [0] * count
    return len(list(gate.glob("request.*")))


def test_only_one_of_many_processes_asks(tmp_path):
    assert workers(tmp_path, 6, seconds=0.3, settle=5.0) == 1


def test_an_account_asked_in_the_meantime_is_not_asked_again(monkeypatch):
    """It was due when the request started. Another process took the claim first."""
    claim = quota._claim

    def overtaken(path):
        monkeypatch.setattr(quota, "_claim", claim)
        assert shown(QuotaService([Account(6.0)])) == 6.0
        return claim(path)

    monkeypatch.setattr(quota, "_claim", overtaken)
    account = Account(1.0)
    assert shown(QuotaService([account])) == 6.0 and account.asked == 0


def test_a_process_can_exit_while_asking_and_blocks_nobody(tmp_path, monkeypatch):
    """An executor's threads would hold up the exit, and a claim in a file would outlive it."""
    assert workers(tmp_path, 1, seconds=60, settle=0.5) == 1
    monkeypatch.setattr(quota, "CACHE_DIR", tmp_path)
    assert shown(QuotaService([Account(1.0)])) == 1.0
