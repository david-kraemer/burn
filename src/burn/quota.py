"""Poll the accounts behind the agents, without waiting for them.

:class:`QuotaService` polls every quota adapter in the background and keeps the
newest reading of each. Below it is the engine the adapters share: one cache
file per account carries the reading, the request interval, the claim to make
the next request, and the backoff after a failure, across every burn process.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import json
import os
import pathlib
import time
import typing
from collections.abc import Callable, Iterable

from .background import Stop, run_detached
from .model import Credits, Quota, Reading, Source, Spend

if typing.TYPE_CHECKING:
    from .adapters.base import QuotaAdapter

__all__ = ["QuotaService"]

# Each ``burn --once`` starts a new process. An in-process interval would not
# limit requests across processes. The cache shares the interval and provides
# the window shape for the first frame.
CACHE_DIR = pathlib.Path.home() / ".cache" / "burn"

# Request interval. The cache carries it across processes. The lease stops
# instances on the same interval from requesting together.
QUOTA_TTL = 120.0
# Data older than this interval keeps its window shape. It does not keep its values.
QUOTA_STALE = 900.0
# Maximum delay after a failed request. Delays double from QUOTA_TTL up to it.
MAX_BACKOFF = 900.0

# How long close() lets stopped polls release their claims. A poll whose process
# was killed needs a few milliseconds. One blocked in the network never makes
# it; its claim expires instead.
CLOSE_GRACE = 0.2

# Window groups in shortest-first order. Put unknown groups last.
ORDER = ("session", "weekly", "monthly")


class QuotaService:
    """The newest reading of every account, polled in the background.

    Call it from one thread. Each adapter has at most one poll running, on a
    thread of its own.
    """

    def __init__(self, adapters: Iterable[QuotaAdapter], *, remote: bool = True) -> None:
        self._adapters = tuple(adapters)
        self._remote = remote
        self._stop = Stop()
        self._readings: dict[Source, Reading] = {}
        self._polling: dict[Source, concurrent.futures.Future[Reading | None]] = {}
        self._polled: dict[Source, float] = {}

    def __enter__(self) -> QuotaService:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def cached(self) -> dict[Source, Reading]:
        """What any burn process last saved, at once: no request, no subprocess."""
        found = ((adapter.source, adapter.cached()) for adapter in self._adapters)
        return {source: reading for source, reading in found if reading is not None}

    def poll(self, settle: float = 0.0) -> dict[Source, Reading]:
        """Start the polls that are due and return the newest readings.

        Wait up to ``settle`` seconds for running polls. One that is still out
        then shows its cached reading, and a later call collects its answer.
        """
        if not self._remote:
            return {}
        self._collect()
        self._start()
        if settle > 0 and self._polling:
            concurrent.futures.wait(self._polling.values(), timeout=settle)
            self._collect()
        order = (adapter.source for adapter in self._adapters)
        return {source: self._readings[source] for source in order if source in self._readings}

    def close(self) -> None:
        """Stop polling. Kill what the polls started, and wait for no request."""
        self._stop.set()
        concurrent.futures.wait(self._polling.values(), timeout=CLOSE_GRACE)
        self._polling.clear()

    def _start(self) -> None:
        """Start a poll of each account that is due, on its own schedule."""
        now = time.time()
        for adapter in self._adapters:
            source = adapter.source
            waited = now - self._polled.get(source, 0.0)
            if self._stop.is_set() or source in self._polling or waited < QUOTA_TTL:
                continue
            if source not in self._readings and (cached := adapter.cached()) is not None:
                # Set the meter height from the cached window shape before the
                # first request. Add the values when the request completes.
                self._readings[source] = cached
            self._polled[source] = now
            self._polling[source] = run_detached(lambda ask=adapter.poll: ask(self._stop))

    def _collect(self) -> None:
        """Keep the answers of completed polls."""
        for source, poll in list(self._polling.items()):
            if not poll.done():
                continue
            del self._polling[source]
            # Keep the previous reading after a request failure. A failed
            # request does not prove that quota data is unknown.
            if poll.exception() is None and (taken := poll.result()) is not None:
                self._readings[source] = taken


# --------------------------------------------------------------- shared engine


@dataclasses.dataclass(frozen=True, slots=True)
class Response:
    """Result from one quota request.

    No payload means the request failed. ``retry_after`` is the wait the
    server asked for, if any.
    """

    payload: dict | None = None
    retry_after: float = 0.0


def reading_cached(cache: pathlib.Path) -> Reading | None:
    """Return the reading saved at ``cache``: pending if its values are stale."""
    return _usable(_cached(cache)[0])


def reading_polled(
    cache: pathlib.Path,
    timeout: float,
    reported: Callable[[], Response],
    taken: Callable[[float, dict], Reading],
    stop: Stop | None = None,
) -> Reading | None:
    """Return cached data, or request new data if it is due and unclaimed.

    ``reported`` makes one request. ``taken`` converts its payload to a
    reading. The cache at ``cache`` carries the interval, the claim and the
    backoff across processes. Once ``stop`` is set, claim and request nothing:
    the process may exit before it can release the claim. A request that fails
    after that was cut short by burn itself, so it delays nobody.
    """
    stop = stop or Stop()
    stored, blocked, _ = _cached(cache)
    now = time.time()
    # Draw current data and blocked data as they stand. TTL is shorter than
    # STALE. Current data is never marked pending.
    if stop.is_set() or not _due(stored, blocked, now) or not _leased(cache, timeout):
        return _usable(stored)
    try:
        # Another process can save between the check and the claim. Read the
        # record again under the claim, so its backoff is the shared one.
        stored, blocked, backoff = _cached(cache)
        if stop.is_set() or not _due(stored, blocked, now):
            return _usable(stored)
        answer = reported()
        if answer.payload is None and stop.is_set():
            return _usable(stored)
        # Save before the claim drops, so the next claimant reads this answer.
        return _recorded(cache, answer, taken, stored, backoff, now)
    finally:
        _release(cache)


def group_rank(group: str) -> int:
    """Where a window group sorts, shortest first and unknown ones last."""
    return ORDER.index(group) if group in ORDER else len(ORDER)


# -------------------------------------------------------------------- internals


def _due(stored: Reading | None, blocked: float, now: float) -> bool:
    """Return true if the data expired and the rate-limit delay ended."""
    return now >= blocked and (stored is None or now - stored.at >= QUOTA_TTL)


def _usable(stored: Reading | None) -> Reading | None:
    """Return current values, or the window shape if values are stale."""
    if stored is None:
        return None
    if time.time() - stored.at < QUOTA_STALE:
        return stored
    return dataclasses.replace(stored, pending=True)


def _recorded(
    cache: pathlib.Path,
    answer: Response,
    taken: Callable[[float, dict], Reading],
    stored: Reading | None,
    backoff: float,
    now: float,
) -> Reading | None:
    """Save one response and return the data to draw.

    A failure of any kind delays the next request from every process. A
    success clears the delay.
    """
    if answer.payload is None:
        delay = _backoff(backoff, answer.retry_after)
        _save(cache, stored, retry_at=now + delay, backoff=delay)
        return _usable(stored)
    reading = taken(now, answer.payload)
    _save(cache, reading)
    return reading


def _backoff(last: float, asked: float) -> float:
    """Return the delay after a failure: double the last delay, at least QUOTA_TTL.

    A longer wait asked for by the server wins. MAX_BACKOFF caps both.
    """
    return min(max(asked, 2 * last, QUOTA_TTL), MAX_BACKOFF)


def _cached(cache: pathlib.Path) -> tuple[Reading | None, float, float]:
    """Return the last saved reading, the next request time, and the last delay."""
    try:
        stored = json.loads(cache.read_text())
    except (OSError, ValueError):
        return None, 0.0, 0.0  # Request new data for missing or invalid data.
    if not isinstance(stored, dict):
        return None, 0.0, 0.0
    try:
        blocked = float(stored.get("retry_at") or 0.0)
        backoff = float(stored.get("backoff") or 0.0)
    except (TypeError, ValueError):
        blocked = backoff = 0.0
    if not stored.get("at"):
        return None, blocked, backoff  # A request failed before the first reading.
    try:
        return (
            Reading(
                at=float(stored["at"]),
                windows=tuple(Quota(**window) for window in stored["windows"]),
                spend=Spend(**stored["spend"]) if stored.get("spend") else None,
                credits=Credits(**stored["credits"]) if stored.get("credits") else None,
            ),
            blocked,
            backoff,
        )
    except (ValueError, TypeError, KeyError):
        return None, blocked, backoff


def _leased(cache: pathlib.Path, timeout: float) -> bool:
    """Claim the right to make the next request.

    Instances started together can read the cache at the same moment. They
    can then all request data at every interval. Only one process can create
    the claim. A claim lasts longer than a request. A claim from a dead
    process expires.
    """
    lease = cache.with_suffix(".lease")
    try:
        lease.parent.mkdir(parents=True, exist_ok=True)
        if time.time() - lease.stat().st_mtime < timeout * 2:
            return False  # Another instance is part-way through a request.
        lease.unlink(missing_ok=True)  # A process died while holding the claim.
    except OSError:
        pass  # No claim exists, or the claim cannot be read.
    try:
        os.close(os.open(lease, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False  # Another instance created the claim first.
    except OSError:
        return True  # The claim is optional. Do not block the request.
    return True


def _release(cache: pathlib.Path) -> None:
    """Remove the request claim."""
    with contextlib.suppress(OSError):
        cache.with_suffix(".lease").unlink(missing_ok=True)


def _save(
    cache: pathlib.Path, taken: Reading | None, retry_at: float = 0.0, backoff: float = 0.0
) -> None:
    """Save a reading with a temporary file."""
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        scratch = cache.with_suffix(f".{os.getpid()}.tmp")
        scratch.write_text(json.dumps(_record(taken, retry_at, backoff)))
        scratch.replace(cache)
    except OSError:
        pass  # The cache is optional.


def _record(taken: Reading | None, retry_at: float = 0.0, backoff: float = 0.0) -> dict:
    """Convert a reading to JSON-compatible values.

    ``retry_at`` is when any process may request next; ``backoff`` is the
    delay that set it, which the next failure doubles.
    """
    if taken is None:
        return {
            "at": None,
            "windows": [],
            "spend": None,
            "credits": None,
            "retry_at": retry_at,
            "backoff": backoff,
        }
    return {
        "at": taken.at,
        "windows": [dataclasses.asdict(window) for window in taken.windows],
        "spend": dataclasses.asdict(taken.spend) if taken.spend is not None else None,
        "credits": dataclasses.asdict(taken.credits) if taken.credits is not None else None,
        "retry_at": retry_at,
        "backoff": backoff,
    }
