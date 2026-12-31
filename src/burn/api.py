"""Burn's data for other programs: one snapshot document, or a stream of them.

The document is plain data (dicts, lists, numbers, strings), the same shape
``burn --json`` prints. A long-running consumer should iterate
:func:`burn_documents`: it keeps one :class:`~burn.ingest.Tailer`, so each
document reads only the bytes appended since the last one, and quota is
requested no more often than the shared cache allows.

    import asyncio
    import burn

    print(asyncio.run(burn.burn_latest(window=60)))

    async def watch():
        async for doc in burn.burn_documents(window=60, interval=5):
            ...

Fields may be added; existing ones keep their names and meaning.
``BURN_SCHEMA`` changes only when a field is removed or redefined.

Quota. ``quotas`` maps an agent key ("cc", "cx", "ag") to that agent's
account data; an agent with no data has no key. Each entry holds
``windows`` (name, group, used_percent, resets_at, scope, active),
``spend`` (Claude's extra usage, used against a cap, or null), ``credits``
(Antigravity's balance, ``{"remaining": n}``, or null), ``at`` and
``pending``. Quota is account-wide: ``source`` does not narrow it.

Quota freshness. ``at`` in an entry is the epoch at which its values were
fetched (for Codex, the time of the transcript event that reported them);
the document's ``at`` minus it is their age. Claude and Antigravity values
are refreshed at most every two minutes, and less often while requests
fail (the delay doubles up to fifteen minutes). ``pending`` is true once
the values are older than fifteen minutes (``QUOTA_STALE``): they are then
still present, but only so the windows' names and order stay known; treat
their percentages, reset times and balances as unknown.

Schema 2 replaced schema 1's ``quota``, ``quota_at``, ``quota_pending``,
``spend`` and ``codex`` fields with ``quotas``.
"""

from __future__ import annotations

import asyncio
import dataclasses
import time
from collections.abc import AsyncIterator

from .analysis import rates_ready
from .ingest import Tailer
from .model import Reading, Snapshot
from .quota import AG_QUOTA_TIMEOUT, QUOTA_TIMEOUT
from .state import View, view_rows

__all__ = ["BURN_SCHEMA", "burn_document", "burn_documents", "burn_latest"]

BURN_SCHEMA = 2

# The longest any first sample waits for quota data: the slowest source's deadline.
SETTLE = max(QUOTA_TIMEOUT, AG_QUOTA_TIMEOUT)


async def burn_latest(
    window: int = 300, *, source: str | None = None, sort: str = "weight", remote: bool = True
) -> dict:
    """One document. With ``remote``, wait up to the request deadline for quota data.

    ``source`` keeps one agent's sessions ("cc", "cx" or "ag"); ``sort`` names the
    session field to order by, largest first.
    """
    tailer = Tailer(remote=remote)
    try:
        snapshot = await tailer.sample(window, settle=SETTLE if remote else 0.0)
        await rates_ready()
    finally:
        tailer.close()
    return burn_document(snapshot, View(window=window, source=source, sort=sort))


async def burn_documents(
    window: int = 300,
    *,
    interval: float = 2.0,
    source: str | None = None,
    sort: str = "weight",
    remote: bool = True,
) -> AsyncIterator[dict]:
    """A document every ``interval`` seconds, read incrementally, until the consumer stops.

    The first document waits for quota data as :func:`burn_latest` does. Later ones
    never wait: a quota request runs in the background and its answer appears
    in the first document sampled after it lands.
    """
    tailer = Tailer(remote=remote)
    view = View(window=window, interval=interval, source=source, sort=sort)
    settle = SETTLE if remote else 0.0
    try:
        while True:
            due = time.monotonic() + interval
            snapshot = await tailer.sample(window, settle=settle)
            await rates_ready()
            settle = 0.0
            yield burn_document(snapshot, view)
            await asyncio.sleep(max(0.0, due - time.monotonic()))
    finally:
        tailer.close()


def burn_document(snapshot: Snapshot, view: View) -> dict:
    """The machine-readable form of a snapshot: what the live view shows, as data."""
    return {
        "schema": BURN_SCHEMA,
        "at": snapshot.at,
        "window_minutes": view.window,
        "source": view.source,
        "quotas": {
            source.value: _quota_document(reading) for source, reading in snapshot.quotas.items()
        },
        "sessions": [dataclasses.asdict(row) for row in view_rows(view, snapshot)],
    }


def _quota_document(reading: Reading) -> dict:
    """One agent's quota data. Pending values are kept only for shape; see above."""
    return {
        "at": reading.at,
        "pending": reading.pending,
        "windows": [dataclasses.asdict(window) for window in reading.windows],
        "spend": dataclasses.asdict(reading.spend) if reading.spend else None,
        "credits": dataclasses.asdict(reading.credits) if reading.credits else None,
    }
