"""Poll the agents' accounts for quota data, without waiting for them.

:class:`QuotaService` decides when to ask an account and what to show until it
answers. An :class:`~burn.agents.Account` only knows how to ask.

Every ``burn --once`` is a new process, and several can run together. So what
decides the next request is on disk, in one record per account: its last
reading, and the wait after a failure. A lock beside it lets one process ask at
a time.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import fcntl
import json
import logging
import os
import pathlib
import tempfile
import threading
import time
from collections.abc import Iterable, Iterator

from .agents import ACCOUNTS, Account, QuotaUnavailable
from .background import run_detached
from .model import Credits, Quota, Reading, Source, Spend

__all__ = ["QuotaService"]

CACHE_DIR = pathlib.Path.home() / ".cache" / "burn"

QUOTA_TTL = 120.0  # Ask again when a reading is this old.
QUOTA_STALE = 900.0  # Show a reading this old as pending: its windows, not its values.
MAX_BACKOFF = 900.0  # Delays after failures double from QUOTA_TTL up to this.

# How long close() waits for requests to give up. Each does within a moment of
# being cancelled, once it has killed the processes it started.
CLOSE_GRACE = 1.0

# Silent unless the program configures logging.
logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


class QuotaService:
    """The newest reading of every account, asked for in the background.

    Call it from one thread. It has at most one request running per account.
    """

    def __init__(self, accounts: Iterable[Account] | None = None, *, remote: bool = True) -> None:
        self._accounts = tuple(ACCOUNTS if accounts is None else accounts)
        self._remote = remote
        self._cancel = threading.Event()
        self._requests: dict[Source, concurrent.futures.Future[Record | None]] = {}
        # What this service knows that is not on disk: an outcome it could not
        # save, or that this machine lacks an account.
        self._held: dict[Source, Record] = {}

    def __enter__(self) -> QuotaService:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def cached(self) -> dict[Source, Reading]:
        """The last readings any burn process saved, at once, without asking anyone."""
        shown = {account.source: self._record(account).shown() for account in self._accounts}
        return {source: reading for source, reading in shown.items() if reading is not None}

    def poll(self, settle: float = 0.0) -> dict[Source, Reading]:
        """Ask the accounts that are due, and return the newest readings.

        Wait up to ``settle`` seconds for the answers. An account that is still
        out then shows its cached reading, and a later call has its answer.
        """
        if not self._remote:
            return {}
        self._collect()
        if self._cancel.is_set():
            return self.cached()
        for account in self._accounts:
            source, held = account.source, self._held.get(account.source)
            if source not in self._requests and time.time() >= self._record(account).due_at:
                self._requests[source] = run_detached(
                    lambda account=account, held=held: self._ask(account, held)
                )
        if settle > 0:
            concurrent.futures.wait(self._requests.values(), timeout=settle)
            self._collect()
        return self.cached()

    def close(self) -> None:
        """Cancel the requests still out, and start no more."""
        self._cancel.set()
        concurrent.futures.wait(self._requests.values(), timeout=CLOSE_GRACE)

    def _record(self, account: Account) -> Record:
        """What decides what to show for an account, and when to ask it next."""
        return Record.read(_record_path(account)).merged(self._held.get(account.source))

    def _collect(self) -> None:
        """Take the outcome of every finished request."""
        for source in [source for source, request in self._requests.items() if request.done()]:
            outcome = self._requests.pop(source).result()
            if outcome is None:
                self._held.pop(source, None)
            else:
                self._held[source] = outcome

    def _ask(self, account: Account, held: Record | None) -> Record | None:
        """Ask an account, unless another process is asking or just has. Save the outcome.

        ``held`` is what this service knew that is not on disk. Return the same
        for afterwards: None once the outcome is saved.
        """
        path = _record_path(account)
        with _claim(path.with_suffix(".lock")) as claimed:
            record = Record.read(path).merged(held)
            if not claimed or self._cancel.is_set() or time.time() < record.due_at:
                return held
            try:
                reading = account.fetch(self._cancel)
            except Exception as error:
                if self._cancel.is_set():
                    return held  # Cut short by burn itself, so it delays nobody.
                refused = isinstance(error, QuotaUnavailable)
                if not refused:
                    logger.warning("quota request to %s failed", account.source, exc_info=True)
                record = record.failed(error.retry_after if refused else 0.0)
            else:
                if reading is None:
                    # Not on disk: once it is there, a new process finds it at once.
                    return dataclasses.replace(record, retry_at=time.time() + QUOTA_TTL)
                record = Record(reading)
            return None if record.save(path) else record


# -------------------------------------------------------------------- internals


@dataclasses.dataclass(frozen=True, slots=True)
class Record:
    """What burn knows of one account, as shared between processes."""

    reading: Reading | None = None
    retry_at: float = 0.0  # After a failure, when to ask again.
    backoff: float = 0.0  # The delay that set it. The next failure doubles it.

    @property
    def due_at(self) -> float:
        """When to ask next."""
        return max(self.retry_at, self.reading.at + QUOTA_TTL if self.reading else 0.0)

    def merged(self, held: Record | None) -> Record:
        """This record from disk, or the one ``held`` in memory if that says more.

        The newer reading wins, however long the other would wait: some process
        got an answer since. With the same reading, the longer wait wins.
        """
        if held is None:
            return self
        return max(self, held, key=lambda r: (r.reading.at if r.reading else 0.0, r.due_at))

    def shown(self) -> Reading | None:
        """The reading to draw: pending, once its values are too old to trust."""
        if self.reading is None or time.time() - self.reading.at < QUOTA_STALE:
            return self.reading
        return dataclasses.replace(self.reading, pending=True)

    def failed(self, retry_after: float) -> Record:
        """This record after one more failure. The longer of the two waits wins."""
        delay = min(max(retry_after, 2 * self.backoff, QUOTA_TTL), MAX_BACKOFF)
        return Record(self.reading, retry_at=time.time() + delay, backoff=delay)

    @classmethod
    def read(cls, path: pathlib.Path) -> Record:
        """The saved record, or as much of it as makes sense."""
        try:
            saved = json.loads(path.read_text())
            waits = float(saved.get("retry_at") or 0.0), float(saved.get("backoff") or 0.0)
        except (OSError, ValueError, TypeError, AttributeError):
            return cls()
        try:
            reading = Reading(
                at=float(saved["at"]),
                windows=tuple(Quota(**window) for window in saved["windows"]),
                spend=Spend(**saved["spend"]) if saved.get("spend") else None,
                credits=Credits(**saved["credits"]) if saved.get("credits") else None,
            )
        except (ValueError, TypeError, KeyError):
            reading = None  # No request has succeeded yet, or the format changed.
        return cls(reading, *waits)

    def save(self, path: pathlib.Path) -> bool:
        """Replace the saved record in one step. Return whether that worked."""
        fields = {"at": None, "windows": []} if self.reading is None else {
            "at": self.reading.at,
            "windows": [dataclasses.asdict(window) for window in self.reading.windows],
            "spend": self.reading.spend and dataclasses.asdict(self.reading.spend),
            "credits": self.reading.credits and dataclasses.asdict(self.reading.credits),
        }
        waits = {"retry_at": self.retry_at, "backoff": self.backoff}
        try:
            descriptor, scratch = tempfile.mkstemp(dir=path.parent, prefix=path.stem)
        except OSError:
            return False
        try:
            with os.fdopen(descriptor, "w") as handle:
                json.dump({**fields, **waits}, handle)
            os.replace(scratch, path)
        except OSError:
            with contextlib.suppress(OSError):
                os.unlink(scratch)
            return False
        return True


def _record_path(account: Account) -> pathlib.Path:
    return CACHE_DIR / f"quota-{account.source}.json"


@contextlib.contextmanager
def _claim(path: pathlib.Path) -> Iterator[bool]:
    """Hold the only right to ask an account. Give False if another process has it.

    The system drops the lock when its holder exits, however it exits, so no
    claim outlives its process. Where files cannot be locked, everyone may ask.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a")
    except OSError:
        yield True
        return
    with handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            claimed = False
        except OSError:
            claimed = True
        else:
            claimed = True
        yield claimed
