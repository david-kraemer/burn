"""Poll the agents' accounts for quota data, without waiting for them.

:class:`QuotaService` decides when to ask an account and what to show until it
answers. An :class:`~burn.agents.Account` only knows how to ask.

Every ``burn --once`` is a new process, and several can run together. So they
share one record per account on disk, and a lock beside it lets one process ask
at a time.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import json
import logging
import pathlib
import threading
import time
from collections.abc import Iterable, Iterator

from .agents import ACCOUNTS, Account, QuotaUnavailable
from .model import Credits, Quota, Reading, Source, Spend

__all__ = ["QuotaService"]

CACHE_DIR = pathlib.Path.home() / ".cache" / "burn"

QUOTA_TTL = 120.0  # Ask again when a reading is this old.
QUOTA_STALE = 900.0  # Show a reading this old as pending: its windows, not its values.
MAX_BACKOFF = 900.0  # Delays after failures double from QUOTA_TTL up to this.

# Silent unless the program configures logging.
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class QuotaService:
    """The newest reading of every account, asked for in the background.

    Requests run on daemon threads, so a program can exit without waiting for
    them. Call the service from one thread at a time.
    """

    def __init__(self, accounts: Iterable[Account] | None = None, *, remote: bool = True) -> None:
        if accounts is None:
            accounts = ACCOUNTS
        self._accounts = tuple(accounts) if remote else ()
        self._records = {account.source: Record() for account in self._accounts}
        self._requests: dict[Source, threading.Thread] = {}

    def poll(self) -> None:
        """Take what other processes saved, and ask the accounts that are due."""
        for account in self._accounts:
            source = account.source
            self._refresh(source)
            asking = source in self._requests and self._requests[source].is_alive()
            if time.time() >= self._records[source].due_at and not asking:
                request = threading.Thread(target=self._ask, args=(account,), daemon=True)
                self._requests[source] = request
                request.start()

    def readings(self, settle: float = 0.0) -> dict[Source, Reading]:
        """The newest readings, after waiting up to ``settle`` seconds for requests still out."""
        deadline = time.monotonic() + settle
        for request in self._requests.values():
            left = max(0.0, deadline - time.monotonic())
            request.join(min(left, threading.TIMEOUT_MAX))
        return self._held()

    def cached(self) -> dict[Source, Reading]:
        """The newest readings any process has saved. Asks and waits for nobody."""
        for source in self._records:
            self._refresh(source)
        return self._held()

    def _held(self) -> dict[Source, Reading]:
        """The readings in memory, each pending once it is too old to show."""
        found = {}
        for source, record in self._records.items():
            if record.reading is not None:
                stale = time.time() - record.reading.at >= QUOTA_STALE
                found[source] = dataclasses.replace(record.reading, pending=stale)
        return found

    def _refresh(self, source: Source) -> None:
        """Take the record on disk if it was written after the one in memory."""
        saved = _record_loaded(_record_path(source))
        if saved.written_at > self._records[source].written_at:
            self._records[source] = saved

    def _ask(self, account: Account) -> None:
        """Ask an account, unless another process is asking or just has."""
        source = account.source
        path = _record_path(source)
        with _claim(path.with_suffix(".lock")) as claimed:
            self._refresh(source)
            known = self._records[source]
            if not claimed or time.time() < known.due_at:
                return
            try:
                reading = account.fetch()
            except QuotaUnavailable as refusal:
                record = _record_failed(known, refusal.retry_after)
            except Exception:
                logger.exception("quota request to %s failed", source)
                record = _record_failed(known)
            else:
                now = time.time()
                if reading is None:
                    # Not saved: another process may find the account.
                    self._records[source] = Record(now, now + QUOTA_TTL, reading=known.reading)
                    return
                record = Record(now, reading.at + QUOTA_TTL, reading=reading)
            self._records[source] = record
            _save_record(record, path)


# -------------------------------------------------------------------- internals


@dataclasses.dataclass(frozen=True, slots=True)
class Record:
    """The outcome of the last request to one account."""

    written_at: float = 0.0  # Of two records, the later one counts.
    due_at: float = 0.0  # When to ask next.
    backoff: float = 0.0  # The delay after a failure. The next failure doubles it.
    reading: Reading | None = None  # The last one, kept through failures.


def _record_failed(known: Record, retry_after: float = 0.0) -> Record:
    """The record after one more failure. The longer of the two waits wins."""
    now = time.time()
    backoff = min(max(retry_after, 2 * known.backoff, QUOTA_TTL), MAX_BACKOFF)
    return Record(now, now + backoff, backoff, known.reading)


def _record_path(source: Source) -> pathlib.Path:
    return CACHE_DIR / f"quota-{source}.json"


def _record_loaded(path: pathlib.Path) -> Record:
    """The saved record, or an empty one if there is none that makes sense."""
    try:
        saved = json.loads(path.read_text())
        reading = saved["reading"]
        if reading is not None:
            spend, credits = reading["spend"], reading["credits"]
            reading = Reading(
                at=float(reading["at"]),
                windows=tuple(Quota(**window) for window in reading["windows"]),
                spend=None if spend is None else Spend(**spend),
                credits=None if credits is None else Credits(**credits),
            )
        return Record(
            float(saved["written_at"]), float(saved["due_at"]), float(saved["backoff"]), reading
        )
    except (OSError, ValueError, KeyError, TypeError):
        return Record()


def _save_record(record: Record, path: pathlib.Path) -> None:
    """Replace the saved record in one step. Only the holder of the claim may."""
    scratch = path.with_suffix(".tmp")
    with contextlib.suppress(OSError):  # It is a cache, and memory has the record.
        scratch.write_text(json.dumps(dataclasses.asdict(record)))
        scratch.replace(path)


@contextlib.contextmanager
def _claim(path: pathlib.Path) -> Iterator[bool]:
    """Hold the only right to ask an account. Give False if another process has it.

    The system drops the lock when its holder exits, however it exits.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a")
    except OSError:  # With nowhere to share a lock, everyone may ask.
        yield True
        return
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            claimed = True
        except OSError:
            claimed = False
        yield claimed
