"""Select calls from a snapshot and summarize them, as plain records.

:class:`Query` says which data; the functions here answer it. The Rich
views and the JSON documents both draw from these records, so a number is
computed in one place whichever way it is shown.

Two ways to narrow. :func:`query_snapshot` keeps exactly the matching calls,
which suits sums such as spend by project. :func:`query_whole` keeps every
call of each session that matched. Context growth, idle gaps and compactions
compare a call with the one before it, so a session that moved between
projects must not lose the calls it made elsewhere.
"""

from __future__ import annotations

import collections
import dataclasses
from collections.abc import Iterable, Mapping, Sequence

from .analysis import (
    Blame,
    Cost,
    Reconciliation,
    Waste,
    calls_attribution,
    calls_cost,
    calls_resumes,
    calls_sessions,
    calls_waste,
    costs_total,
    snapshot_table,
)
from .model import (
    CACHE_TTL,
    Call,
    CostSource,
    Row,
    Snapshot,
    Source,
    Usage,
    calls_compactions,
)

__all__ = ["Query"]

# Session-row fields the table can be ordered by, in the order the live view cycles.
SORT_FIELDS = ("weight", "rate", "cost", "ctx", "cache", "think", "session")


@dataclasses.dataclass(frozen=True, slots=True)
class Query:
    """Which data to report. Holds nothing about how it is drawn.

    ``source``, ``sessions``, ``project`` and ``needle`` each narrow the data;
    unset, they match everything. ``sort`` and ``reverse`` order the session
    table. ``top`` bounds the ranked lists of the detail reports; it never
    cuts the session table.
    """

    window: int = 300  # minutes of history
    source: Source | None = None
    sessions: tuple[str, ...] = ()  # session IDs or prefixes; any may match
    project: str | None = None  # exact project name
    needle: str = ""  # substring of session, project, model or agent
    sort: str = "weight"
    reverse: bool = True
    top: int = 15

    def __post_init__(self) -> None:
        # A bare string would iterate as one-letter prefixes, and an empty
        # prefix matches every session: both silently select the wrong data.
        if isinstance(self.sessions, str):
            raise TypeError("sessions must be a sequence of session IDs, not one string")
        object.__setattr__(self, "sessions", tuple(self.sessions))
        if not all(target.strip() for target in self.sessions):
            raise ValueError("a session ID must not be blank")

    @property
    def seconds(self) -> float:
        return self.window * 60


# ------------------------------------------------------------------- narrowing


def query_snapshot(query: Query, snapshot: Snapshot) -> Snapshot:
    """Exactly the matching calls, with the tool results of their sessions."""
    narrowed = _narrowed(query, snapshot)
    if not query.needle:
        return narrowed
    found = {(r.source, r.session, r.project) for r in snapshot_table(narrowed, query.needle)}
    return _with_calls(
        narrowed, (c for c in narrowed.calls if (c.source, c.session, c.project) in found)
    )


def query_whole(query: Query, snapshot: Snapshot) -> Snapshot:
    """Every call in the window of each session with a matching call."""
    windowed = snapshot.since(query.seconds).from_agent(query.source)
    if not (query.sessions or query.needle or query.project is not None):
        return windowed
    chosen = {c.session for c in query_snapshot(query, snapshot).calls}
    return _with_calls(windowed, (c for c in windowed.calls if c.session in chosen))


def query_rows(query: Query, snapshot: Snapshot) -> list[Row]:
    """The filtered and sorted session table. Ties go by weight, unknown costs last."""

    def order(row: Row) -> tuple:
        value = getattr(row, query.sort)
        known = value is not None
        return known == query.reverse, value if known else 0, row.weight

    table = snapshot_table(_narrowed(query, snapshot), query.needle)
    return sorted(table, key=order, reverse=query.reverse)


def targets_sessions(targets: Iterable[str], calls: Iterable[Call]) -> Mapping[str, list[str]]:
    """The sessions each target matches; an empty list for a target with none."""
    sessions = list(dict.fromkeys(c.session for c in calls))
    return {target: [s for s in sessions if s.startswith(target)] for target in targets}


# ----------------------------------------------------------------------- tools


@dataclasses.dataclass(frozen=True, slots=True)
class Attribution:
    """Context growth by tool, costliest first, and its totals."""

    tools: tuple[Blame, ...]

    @property
    def added(self) -> float:
        return sum(b.added for b in self.tools)

    @property
    def carried(self) -> float:
        return sum(b.carried for b in self.tools)

    @property
    def cost(self) -> Cost:
        return costs_total((b.cost, b.cost_source) for b in self.tools)


def snapshot_attribution(snapshot: Snapshot) -> Attribution:
    """Attribute a snapshot's context growth to its tools."""
    return Attribution(tuple(calls_attribution(snapshot.calls, snapshot.tools)))


# ----------------------------------------------------------------------- turns


@dataclasses.dataclass(frozen=True, slots=True)
class Turn:
    """One prompt and the requests made to answer it."""

    when: float
    source: Source
    session: str
    project: str
    calls: int
    weight: float
    cost: float | None
    cost_source: CostSource | None
    prompt: str


def calls_turns(calls: Iterable[Call]) -> list[Turn]:
    """Every prompt in the calls, most expensive first."""
    grouped: dict[tuple[str, str], list[Call]] = collections.defaultdict(list)
    for call in calls:
        if call.prompt:
            grouped[(call.session, call.prompt)].append(call)
    turns = []
    for (session, prompt), items in grouped.items():
        first, weight = items[0], sum(c.weight for c in items)
        about = first.at, first.source, session, first.project, len(items), weight
        turns.append(Turn(*about, *calls_cost(items), prompt))
    # "Most expensive" is dollars, not tokens: a heavily-used cheap model
    # can outweigh a pricier one in tokens while costing less.
    return sorted(turns, key=_dearest_first)


# -------------------------------------------------------------------- sessions


@dataclasses.dataclass(frozen=True, slots=True)
class ModelUse:
    """One model's share of some calls."""

    model: str
    calls: int
    weight: float
    cost: float | None
    cost_source: CostSource | None


@dataclasses.dataclass(frozen=True, slots=True)
class Rollup:
    """Usage summed over calls. Meaningful across sessions as well as within one."""

    calls: int
    first: float | None
    last: float | None
    weight: float
    cost: float | None
    cost_source: CostSource | None
    cache: float  # percent of input tokens read from cache
    input: int
    cache_write: int
    cache_read: int
    output: int
    cache_5m: int
    cache_1h: int
    think: int
    fanout: bool
    models: tuple[ModelUse, ...]  # heaviest first


@dataclasses.dataclass(frozen=True, slots=True)
class Detail:
    """One session's usage and the course of its context."""

    session: str
    parent_session_id: str | None
    source: Source
    projects: tuple[str, ...]  # in the order first used
    contexts: tuple[int, ...]  # the main thread's context at each request
    compactions: int
    usage: Rollup

    @property
    def ctx(self) -> int:
        return self.contexts[-1]

    @property
    def peak(self) -> int:
        return max(self.contexts)


def calls_rollup(calls: Sequence[Call]) -> Rollup:
    """Sum calls from any number of sessions."""
    total = sum((c.usage for c in calls), Usage())
    cost, cost_source = calls_cost(calls)
    models: dict[str, list[Call]] = collections.defaultdict(list)
    for call in calls:
        models[call.model].append(call)
    used = [
        ModelUse(model, len(made), sum(c.weight for c in made), *calls_cost(made))
        for model, made in models.items()
    ]
    return Rollup(
        calls=len(calls),
        first=min((c.at for c in calls), default=None),
        last=max((c.at for c in calls), default=None),
        weight=sum(c.weight for c in calls),
        cost=cost,
        cost_source=cost_source,
        cache=100 * total.cache_read / max(total.prefix, 1),
        input=total.input,
        cache_write=total.cache_write,
        cache_read=total.cache_read,
        output=total.output,
        cache_5m=sum(c.cache_5m for c in calls),
        cache_1h=sum(c.cache_1h for c in calls),
        think=sum(c.thinking for c in calls),
        fanout=any(c.fanout for c in calls),
        models=tuple(sorted(used, key=lambda m: -m.weight)),
    )


def calls_detail(calls: Sequence[Call]) -> Detail:
    """Describe the session that made ``calls``, which must not be empty."""
    # Context belongs to the main thread; subagent requests have their own.
    own = [c for c in calls if not c.sidechain] or calls
    return Detail(
        session=calls[0].session,
        parent_session_id=calls[0].parent_session_id,
        source=calls[0].source,
        projects=tuple(dict.fromkeys(c.project for c in calls)),
        contexts=tuple(c.prefix for c in own),
        compactions=calls_compactions(own),
        usage=calls_rollup(calls),
    )


# ----------------------------------------------------------------------- spend


@dataclasses.dataclass(frozen=True, slots=True)
class ProjectSpend:
    """One agent's usage in one project."""

    source: Source
    project: str
    calls: int
    weight: float
    cost: float | None
    cost_source: CostSource | None


def calls_spend(calls: Iterable[Call]) -> list[ProjectSpend]:
    """Usage by agent and project, most expensive first."""
    grouped: dict[tuple[Source, str], list[Call]] = collections.defaultdict(list)
    for call in calls:
        grouped[(call.source, call.project)].append(call)
    spent = [
        ProjectSpend(
            source,
            project,
            len(items),
            sum(c.weight for c in items),
            *calls_cost(items),
        )
        for (source, project), items in grouped.items()
    ]
    return sorted(spent, key=_dearest_first)


# ----------------------------------------------------------------------- waste


@dataclasses.dataclass(frozen=True, slots=True)
class Recreation:
    """One session's cache writes, by tier, and its resumes after idling."""

    session: str
    cache_write: int
    cache_5m: int
    cache_1h: int
    resumes: int


@dataclasses.dataclass(frozen=True, slots=True)
class CacheReport:
    """Cache re-creation in total and by session, heaviest writer first."""

    waste: Waste
    sessions: tuple[Recreation, ...]


def calls_recreation(calls: Sequence[Call]) -> CacheReport:
    """Measure cache re-creation against the short cache lifetime."""
    sessions = [
        Recreation(
            session=session,
            cache_write=sum(c.usage.cache_write for c in items),
            cache_5m=sum(c.cache_5m for c in items),
            cache_1h=sum(c.cache_1h for c in items),
            resumes=calls_resumes(items, CACHE_TTL),
        )
        for session, items in calls_sessions(calls).items()
    ]
    return CacheReport(
        waste=calls_waste(calls, CACHE_TTL),
        sessions=tuple(
            sorted((s for s in sessions if s.cache_write), key=lambda s: -s.cache_write)
        ),
    )


# ----------------------------------------------------------------------- audit


@dataclasses.dataclass(frozen=True, slots=True)
class Audit:
    """Reconciled sessions, widest gap first, and the spread of the gaps."""

    entries: tuple[Reconciliation, ...]
    median: float | None  # the upper one, when the count is even
    worst: float | None


def reconciliations_audit(found: Iterable[Reconciliation]) -> Audit:
    """Rank reconciled sessions by the size of their unseen share."""
    entries = tuple(sorted(found, key=lambda r: -abs(r.unseen)))
    if not entries:
        return Audit((), None, None)
    gaps = sorted(entry.unseen for entry in entries)
    return Audit(entries, median=gaps[len(gaps) // 2], worst=max(gaps, key=abs))


# -------------------------------------------------------------------- internals


def _narrowed(query: Query, snapshot: Snapshot) -> Snapshot:
    """Apply every filter but the needle, which matches table rows, not calls."""
    narrowed = snapshot.since(query.seconds).from_agent(query.source)
    if not query.sessions and query.project is None:
        return narrowed
    return _with_calls(narrowed, (c for c in narrowed.calls if _selected(query, c)))


def _selected(query: Query, call: Call) -> bool:
    if query.project is not None and call.project != query.project:
        return False
    return not query.sessions or call.session.startswith(query.sessions)


def _dearest_first(entry: Turn | ProjectSpend) -> tuple:
    """The sort key for rankings by dollars: unknown costs last, ties by weight."""
    return entry.cost is None, -(entry.cost or 0.0), -entry.weight


def _with_calls(snapshot: Snapshot, calls: Iterable[Call]) -> Snapshot:
    """The snapshot with only ``calls`` and the tool results of their sessions."""
    kept = tuple(calls)
    sessions = {c.session for c in kept}
    return dataclasses.replace(
        snapshot, calls=kept, tools=tuple(t for t in snapshot.tools if t.session in sessions)
    )
