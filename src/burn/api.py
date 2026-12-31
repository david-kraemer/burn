"""Burn's data for other programs, as documents of plain data.

Every document is made of dicts, lists, numbers and strings, the same shape
``burn --json`` or ``burn <command> --json`` prints.

The snapshot document holds quota and one row per session. A long-running
consumer should iterate
:func:`burn_documents`: it keeps one :class:`~burn.store.MemoryStore`, so each
document reads only the bytes appended since the last one, and quota is
requested no more often than the shared cache allows.

    import burn

    print(burn.burn_latest(window=60))

    for doc in burn.burn_documents(window=60, interval=5):
        ...

Every function here is synchronous. To stay responsive while one runs, call it
from a thread.

The report documents each answer one question about a :class:`~burn.query.Query`:

    query = burn.Query(window=1440, project="burn")
    burn.burn_tools(query)
    burn.burn_session(["01a2cc27", "7f3e"])

``burn_tools(query)`` reads the transcripts and returns the document;
``burn_tools_document(snapshot, query)`` builds it from a snapshot already
read, so one ``burn.MemoryStore().sync(window).snapshot()`` can serve several
documents. The snapshot must reach back at least ``query.window``
minutes. Reports never request quota.

Each report document carries ``schema`` and ``at``, and a ``totals`` (for
``burn_verify``, ``summary``) computed before ``Query.top`` cuts the lists.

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

Sessions. ``session_id`` is the whole ID and ``session`` its first 12
characters, as screens show it. ``parent_session_id`` names the session that
started this one, or is null if none did or the transcript does not say.

Costs. ``cost_source`` says what the ``cost`` beside it is: "reconciled" with
what Claude Code billed, or "estimated", in full or in part, at list prices. An
estimate leaves out requests with no known price. If no request has one, both
are null.

Schema 3 made ``session_id`` the whole ID beside ``session``, and an unknown
``cost`` null instead of zero. Schema 2 replaced schema 1's ``quota``,
``quota_at``, ``quota_pending``, ``spend`` and ``codex`` with ``quotas``.
"""

from __future__ import annotations

import dataclasses
import itertools
import time
from collections.abc import Callable, Iterable, Iterator, Sequence

from .agents import ACCOUNTS
from .analysis import (
    Cost,
    Reconciliation,
    calls_sessions,
    costs_total,
    rates_solved,
    rates_warm,
    transcripts_audit,
)
from .model import CACHE_TTL, Reading, Row, Snapshot
from .query import (
    Detail,
    Query,
    Recreation,
    Rollup,
    Turn,
    calls_detail,
    calls_recreation,
    calls_rollup,
    calls_spend,
    calls_turns,
    query_rows,
    query_snapshot,
    query_whole,
    reconciliations_audit,
    snapshot_attribution,
    targets_sessions,
)
from .quota import QuotaService
from .store import MemoryStore, TranscriptStore
from .text import id_short

__all__ = [
    "BURN_SCHEMA",
    "burn_cost",
    "burn_cost_document",
    "burn_document",
    "burn_documents",
    "burn_latest",
    "burn_session",
    "burn_session_document",
    "burn_tools",
    "burn_tools_document",
    "burn_turns",
    "burn_turns_document",
    "burn_verify",
    "burn_verify_document",
    "burn_waste",
    "burn_waste_document",
]

BURN_SCHEMA = 3

# The longest any first sample waits for quota data, from when it is asked for:
# the slowest account's deadline, and a moment for an answer cut off there to land.
SETTLE = max(account.timeout for account in ACCOUNTS) + 0.5


# ------------------------------------------------------------------- snapshots


def burn_latest(
    window: int = 300,
    *,
    source: str | None = None,
    project: str | None = None,
    sessions: Sequence[str] = (),
    sort: str = "weight",
    remote: bool = True,
    cached: bool = False,
    settle: float | None = None,
) -> dict:
    """One document. With ``remote``, wait up to ``settle`` seconds for quota data.

    By default, wait as long as the slowest request may take. With ``settle=0``,
    ask but do not wait. With ``cached``, only read what some process saved.

    ``source`` keeps one agent's sessions ("cc", "cx" or "ag"), ``project`` one
    project's, and ``sessions`` those with the given IDs or prefixes. ``sort``
    names the session field to order by, largest first.
    """
    query = Query(window=window, source=source, project=project, sessions=sessions, sort=sort)
    return burn_document(snapshot_read(window, remote=remote, cached=cached, settle=settle), query)


def burn_documents(
    window: int = 300,
    *,
    interval: float = 2.0,
    source: str | None = None,
    project: str | None = None,
    sessions: Sequence[str] = (),
    sort: str = "weight",
    remote: bool = True,
    cached: bool = False,
    settle: float | None = None,
) -> Iterator[dict]:
    """A document every ``interval`` seconds, read incrementally, until the consumer stops.

    The first document waits for quota data as :func:`burn_latest` does. Later ones
    never wait: a quota request runs in the background and its answer appears
    in the first document sampled after it lands. With ``cached``, none is made,
    and each document shows what other processes have saved by then.
    """
    query = Query(window=window, source=source, project=project, sessions=sessions, sort=sort)
    first = _settled(remote, cached, settle)

    # A generator of its own, so that a bad argument fails here, not at the first document.
    def documents() -> Iterator[dict]:
        store, quotas = MemoryStore(), QuotaService(remote=remote)
        for wait in itertools.chain([first], itertools.repeat(0.0)):
            snapshot = snapshot_sampled(store, quotas, window, cached=cached, settle=wait)
            due = time.monotonic() + interval
            yield burn_document(snapshot, query)
            time.sleep(max(0.0, due - time.monotonic()))

    return documents()


def burn_document(snapshot: Snapshot, query: Query) -> dict:
    """The machine-readable form of a snapshot: what the live view shows, as data."""
    return {
        "schema": BURN_SCHEMA,
        "at": snapshot.at,
        "window_minutes": query.window,
        "source": query.source,
        "quotas": {
            source.value: _quota_document(reading) for source, reading in snapshot.quotas.items()
        },
        "sessions": [_session_document(row) for row in query_rows(query, snapshot)],
    }


# --------------------------------------------------------------------- reports


def burn_tools(query: Query | None = None) -> dict:
    """Read the transcripts and report context growth by tool."""
    return _reported(burn_tools_document, query)


def burn_turns(query: Query | None = None) -> dict:
    """Read the transcripts and report the most expensive prompts."""
    return _reported(burn_turns_document, query)


def burn_session(targets: str | Sequence[str], query: Query | None = None) -> dict:
    """Read the transcripts and report the sessions with the given IDs or prefixes."""
    query = _targeted(targets, query)
    return burn_session_document(snapshot_read(query.window), query.sessions, query)


def burn_cost(query: Query | None = None) -> dict:
    """Read the transcripts and report solved rates and spend by project."""
    return _reported(burn_cost_document, query)


def burn_waste(query: Query | None = None) -> dict:
    """Read the transcripts and report cache re-creation."""
    return _reported(burn_waste_document, query)


def burn_verify() -> dict:
    """Read every closed Claude session and compare observed with billed tokens."""
    at = time.time()
    return burn_verify_document(transcripts_audit(), at)


def burn_tools_document(snapshot: Snapshot, query: Query) -> dict:
    """Context growth and carried cost by tool. ``project`` selects whole sessions."""
    growth = snapshot_attribution(query_whole(query, snapshot))
    return {
        **_heading(snapshot, query),
        "totals": {
            "tools": len(growth.tools),
            "added": growth.added,
            "carried": growth.carried,
            **_cost_document(growth.cost),
        },
        "tools": [dataclasses.asdict(blame) for blame in growth.tools[: query.top]],
    }


def burn_turns_document(snapshot: Snapshot, query: Query) -> dict:
    """Prompts by cost, most expensive first, each with its full text."""
    turns = calls_turns(query_snapshot(query, snapshot).calls)
    return {
        **_heading(snapshot, query),
        "totals": {
            "turns": len(turns),
            "calls": sum(t.calls for t in turns),
            "weight": sum(t.weight for t in turns),
            **_cost_document(costs_total((t.cost, t.cost_source) for t in turns)),
        },
        "turns": [_session_document(turn) for turn in turns[: query.top]],
    }


def burn_session_document(
    snapshot: Snapshot, targets: str | Sequence[str], query: Query | None = None
) -> dict:
    """Every session matching a target, in detail and summed.

    ``matched`` maps each target to the full IDs of the sessions it found, empty when it found
    none. ``targets`` replaces ``query.sessions``. ``project`` selects whole
    sessions.
    """
    query = _targeted(targets, query)
    chosen = query_whole(query, snapshot)
    grouped = calls_sessions(chosen.calls)
    details = sorted(map(calls_detail, grouped.values()), key=lambda d: -d.usage.weight)
    sessions = []
    for detail in details:
        own = dataclasses.replace(chosen, calls=tuple(grouped[detail.session]))
        blamed = snapshot_attribution(own).tools[: query.top]
        sessions.append(
            {**_detail_document(detail), "tools": [dataclasses.asdict(blame) for blame in blamed]}
        )
    return {
        **_heading(snapshot, query),
        "matched": targets_sessions(query.sessions, chosen.calls),
        "totals": {
            "sessions": len(sessions),
            "compactions": sum(d.compactions for d in details),
            **_rollup_document(calls_rollup(chosen.calls)),
        },
        "sessions": sessions,
    }


def burn_cost_document(snapshot: Snapshot, query: Query) -> dict:
    """Solved dollars per weighted megatoken by model, and spend by project."""
    spent = calls_spend(query_snapshot(query, snapshot).calls)
    return {
        **_heading(snapshot, query),
        "rates": [
            {"model": model, "dollars_per_weighted_mtok": rate, "samples": samples}
            for model, (rate, samples) in sorted(rates_solved().items())
        ],
        "totals": {
            "projects": len(spent),
            "calls": sum(s.calls for s in spent),
            "weight": sum(s.weight for s in spent),
            **_cost_document(costs_total((s.cost, s.cost_source) for s in spent)),
        },
        "projects": [dataclasses.asdict(entry) for entry in spent[: query.top]],
    }


def burn_waste_document(snapshot: Snapshot, query: Query) -> dict:
    """Cache re-creation after idling and in flow. ``project`` selects whole sessions."""
    report = calls_recreation(query_whole(query, snapshot).calls)
    return {
        **_heading(snapshot, query),
        "idle_seconds": CACHE_TTL,
        "totals": {
            "sessions": len(report.sessions),
            "idle_tokens": report.waste.idle_tokens,
            "idle_events": report.waste.idle_events,
            "churn_tokens": report.waste.churn_tokens,
            "premium_tokens": report.waste.premium,
            "premium_cost": report.waste.premium_cost,
            "cost_source": report.waste.cost_source,
        },
        "sessions": [_session_document(entry) for entry in report.sessions[: query.top]],
    }


def burn_verify_document(found: Iterable[Reconciliation], at: float) -> dict:
    """Reconciled sessions, widest gap first. Covers all history, so names no window."""
    audit = reconciliations_audit(found)
    return {
        "schema": BURN_SCHEMA,
        "at": at,
        "summary": {"count": len(audit.entries), "median": audit.median, "worst": audit.worst},
        "sessions": [
            {**_session_document(entry), "unseen": entry.unseen} for entry in audit.entries
        ],
    }


# ------------------------------------------------------------------- sampling


def snapshot_read(
    window: int, *, remote: bool = False, cached: bool = False, settle: float | None = None
) -> Snapshot:
    """One snapshot, for a caller that needs no second. See :func:`burn_latest`."""
    wait = _settled(remote, cached, settle)
    return snapshot_sampled(
        MemoryStore(), QuotaService(remote=remote), window, cached=cached, settle=wait
    )


def snapshot_sampled(
    store: TranscriptStore,
    quotas: QuotaService,
    window: int,
    *,
    cached: bool = False,
    settle: float = 0.0,
) -> Snapshot:
    """Read what is new, with billing rates solved and quota data beside it.

    Quota requests run while the transcripts are read and the rates solved. Then
    wait for them only as long as is left of ``settle`` seconds. With ``cached``,
    make no request.
    """
    deadline = time.monotonic() + settle
    if not cached:
        quotas.poll()
    stored = store.sync(window)
    rates_warm()
    left = deadline - time.monotonic()
    return stored.snapshot(quotas.cached() if cached else quotas.readings(settle=left))


# -------------------------------------------------------------------- internals


def _reported(build: Callable[[Snapshot, Query], dict], query: Query | None) -> dict:
    query = query or Query()
    return build(snapshot_read(query.window), query)


def _settled(remote: bool, cached: bool, settle: float | None) -> float:
    """How long the first sample may wait for quota data. Refuse what makes no sense."""
    if cached and not remote:
        raise ValueError("cached shows saved quota data, which remote=False leaves out")
    if settle is None:
        return SETTLE
    if cached or not remote:
        raise ValueError("settle limits the wait for quota requests, and none would be made")
    if not settle >= 0:  # NaN included.
        raise ValueError("settle must not be negative")
    return settle


def _targeted(targets: str | Sequence[str], query: Query | None) -> Query:
    """The query narrowed to ``targets``; one ID may be given bare."""
    sessions = (targets,) if isinstance(targets, str) else tuple(targets)
    if not sessions:
        raise ValueError("name at least one session ID")
    return dataclasses.replace(query or Query(), sessions=sessions)


def _heading(snapshot: Snapshot, query: Query) -> dict:
    """The fields every windowed report opens with."""
    return {
        "schema": BURN_SCHEMA,
        "at": snapshot.at,
        "window_minutes": query.window,
        "source": query.source,
        "project": query.project,
    }


def _session_document(record: Row | Turn | Recreation | Reconciliation) -> dict:
    """A record of one session, with its whole ID and the short one."""
    fields = dataclasses.asdict(record)
    return {"session_id": record.session, **fields, "session": id_short(record.session)}


def _cost_document(cost: Cost) -> dict:
    dollars, source = cost
    return {"cost": dollars, "cost_source": source}


def _detail_document(detail: Detail) -> dict:
    return {
        "session_id": detail.session,
        "session": id_short(detail.session),
        "parent_session_id": detail.parent_session_id,
        "source": detail.source,
        "projects": list(detail.projects),
        "ctx": detail.ctx,
        "peak": detail.peak,
        "compactions": detail.compactions,
        **_rollup_document(detail.usage),
    }


def _rollup_document(rollup: Rollup) -> dict:
    # asdict keeps a tuple a tuple; a document holds only what JSON does.
    return {
        **dataclasses.asdict(rollup),
        "models": [dataclasses.asdict(entry) for entry in rollup.models],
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
