"""Derive attribution, quota, rate, and table data from a snapshot."""

from __future__ import annotations

import collections
import dataclasses
import itertools
import json
import os
import pathlib
import threading
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence

from .agents.claude import CLAUDE_ROOT, claude_usage, transcript_records
from .catalog import burn_model_spec, catalog_cost
from .model import (
    BLOCK,
    CACHE_READ_WEIGHT,
    CACHE_WRITE_WEIGHT,
    FANOUT_TOOLS,
    Call,
    CostSource,
    Row,
    Snapshot,
    Source,
    Tooling,
    Usage,
    calls_threads,
    usage_weight,
)

__all__ = ["Reconciliation"]

# "v2": rates.json holds rates per token weighted without the one-hour price.
RATES_CACHE = pathlib.Path.home() / ".cache" / "burn" / "rates-v2.json"
RATES_TTL = 86400

# Held while rates are solved: concurrent misses would each scan the whole tree
# and share one scratch file.
_SOLVING = threading.Lock()
# The newest solved rates and their epoch. Replaced whole, only by rates_warm(),
# so a reader without the lock never sees one half of a change.
_solved: tuple[int, Mapping[str, tuple[float, int]]] | None = None

# Dollars and where they came from, or two Nones if there is no price.
type Cost = tuple[float | None, CostSource | None]

# A recreated cache token costs 1.25 units. A cache read costs 0.1.
IDLE_PREMIUM = CACHE_WRITE_WEIGHT - CACHE_READ_WEIGHT


# ------------------------------------------------------------------- grouping


def calls_sessions(calls: Iterable[Call]) -> dict[str, list[Call]]:
    """Calls grouped by session, each group in time order."""
    grouped: dict[str, list[Call]] = collections.defaultdict(list)
    for call in calls:
        grouped[call.session].append(call)
    for group in grouped.values():
        group.sort(key=lambda c: c.at)
    return dict(grouped)


def snapshot_table(snapshot: Snapshot, needle: str = "") -> list[Row]:
    """Return one table row per session."""
    groups: dict[tuple[str, str, str], list[Call]] = collections.defaultdict(list)
    for call in snapshot.calls:
        groups[(call.source, call.session, call.project)].append(call)

    rows = []
    for (source, session, project), items in groups.items():
        total = sum((c.usage for c in items), Usage())
        cost, cost_source = calls_cost(items)
        # A subagent's last request says nothing about the session's own context.
        main = [c for c in items if not c.sidechain] or items
        rows.append(
            Row(
                source=source,
                session=session,
                parent_session_id=items[0].parent_session_id,
                project=project,
                model=main[-1].model,
                ctx=main[-1].prefix,
                cache=100 * total.cache_read / max(total.prefix, 1),
                input=total.input,
                cache_write=total.cache_write,
                cache_read=total.cache_read,
                output=total.output,
                cache_5m=sum(c.cache_5m for c in items),
                cache_1h=sum(c.cache_1h for c in items),
                think=sum(c.thinking for c in items),
                weight=sum(c.weight for c in items),
                rate=sum(c.weight for c in items if c.at >= snapshot.at - 300) / 5,
                cost=cost,
                cost_source=cost_source,
                calls=len(items),
                first=items[0].at,
                last=items[-1].at,
                fanout=any(c.fanout for c in items),
            )
        )
    if needle:
        lowered = needle.lower()
        rows = [
            row
            for row in rows
            if lowered in f"{row.session}{row.project}{row.model}{row.source}".lower()
        ]
    return rows


def calls_lanes(
    calls: Iterable[Call], now: float, seconds: float, width: int
) -> dict[str, list[float]]:
    """Return weighted burn by agent and time bucket."""
    step = seconds / width
    series: dict[str, list[float]] = {}
    for call in calls:
        slot = int((call.at - (now - seconds)) / step)
        if 0 <= slot < width:
            series.setdefault(call.source, [0.0] * width)[slot] += call.weight
    return series


# ------------------------------------------------------------------ attribution


@dataclasses.dataclass(frozen=True, slots=True)
class Blame:
    """Context added by one tool and its later read cost."""

    name: str
    added: float
    calls: int
    carried: float
    cost: float | None
    cost_source: CostSource | None


PROMPT = "(prompt / system)"


@dataclasses.dataclass(frozen=True, slots=True)
class Growth:
    """One thread's growth step, pending its tool assignment."""

    start: float
    end: float
    growth: float
    rereads: int  # later requests in the thread, each reading the growth from cache
    source: Source
    model: str

    @property
    def carry(self) -> float:
        """Weighted tokens spent on each token of growth: cached once, then re-read."""
        return CACHE_WRITE_WEIGHT + CACHE_READ_WEIGHT * self.rereads


def calls_attribution(calls: Iterable[Call], tooling: Iterable[Tooling]) -> list[Blame]:
    """Assign context growth (calls minus output) and its later read cost to intervening tools."""
    events = _sessions_of(tooling)
    charged: dict[str, list[tuple[float, Growth]]] = collections.defaultdict(list)

    for session, items in calls_sessions(calls).items():
        steps = list(_growths(items))
        for step, between in zip(steps, _assign(steps, events.get(session, [])), strict=True):
            for name, portion in _shares(between, step.growth):
                charged[name].append((portion, step))

    blamed = []
    for name, parts in charged.items():
        cost, cost_source = costs_total(
            _cache_cost(step.source, step.model, portion, portion * step.rereads)
            for portion, step in parts
        )
        added = sum(portion for portion, _ in parts)
        carried = sum(portion * step.carry for portion, step in parts)
        blamed.append(Blame(name, added, len(parts), carried, cost, cost_source))
    return sorted(blamed, key=lambda b: -b.carried)


# ------------------------------------------------------------------ cache waste


@dataclasses.dataclass(frozen=True, slots=True)
class Waste:
    """Cache recreation split into idle and normal churn."""

    idle_tokens: int
    idle_events: int
    churn_tokens: int
    premium_cost: float | None  # Dollars idling added: each token written again, not read.
    cost_source: CostSource | None

    @property
    def total(self) -> int:
        return self.idle_tokens + self.churn_tokens

    @property
    def premium(self) -> float:
        return self.idle_tokens * IDLE_PREMIUM


def calls_waste(calls: Iterable[Call], ttl: float) -> Waste:
    """Measure cache creation after gaps longer than the cache lifetime."""
    idle: list[Call] = []
    churn = 0
    for items in calls_sessions(calls).values():
        for previous, call in itertools.pairwise(items):
            if not call.usage.cache_write:
                continue
            if call.at - previous.at > ttl:
                idle.append(call)
            else:
                churn += call.usage.cache_write
    cost, cost_source = costs_total(
        _cache_cost(c.source, c.model, c.usage.cache_write, -c.usage.cache_write) for c in idle
    )
    return Waste(sum(c.usage.cache_write for c in idle), len(idle), churn, cost, cost_source)


def calls_resumes(calls: Sequence[Call], ttl: float) -> int:
    """Count cache creations after idle gaps in one session."""
    return sum(1 for a, b in itertools.pairwise(calls) if b.usage.cache_write and b.at - a.at > ttl)


# -------------------------------------------------------------------- the block


def calls_block(calls: Iterable[Call], now: float) -> float | None:
    """Return the open five-hour quota block, if one exists."""
    start = last = None
    for stamp in sorted(c.at for c in calls):
        if start is None or stamp - start >= BLOCK or stamp - last >= BLOCK:
            start = stamp - stamp % 3600
        last = stamp
    if start is None or now - start >= BLOCK:
        return None
    return start


def spend_projected(spent: float, elapsed: float, remaining: float) -> float:
    """Project spend at the end of the quota block."""
    return spent + spent / max(elapsed, 60) * remaining


# ---------------------------------------------------------------------- billing


def rates_fresh() -> bool:
    """Whether the current epoch's rates are solved."""
    return _solved is not None and _solved[0] >= _epoch()


def rates_warm() -> Mapping[str, tuple[float, int]]:
    """Solve the current epoch's rates, unless they are solved already.

    A stale disk cache costs a scan of every Claude transcript, so call this
    before drawing, off any thread that must stay responsive.
    """
    global _solved
    with _SOLVING:
        # Read the clock under the lock. An epoch read while waiting for it
        # could be older than the one just solved.
        epoch = _epoch()
        if _solved is None or epoch > _solved[0]:
            _solved = (epoch, _solve_rates())
        return _solved[1]


def rates_solved() -> Mapping[str, tuple[float, int]]:
    """Dollars per weighted megatoken per model, from closed sessions with no subagent traffic.

    Return the newest rates solved, even if their epoch has ended. Only
    :func:`rates_warm` starts a new epoch, so a frame drawn as the epoch turns
    does not wait for the scan. The first call solves if nothing has yet.
    """
    held = _solved
    return rates_warm() if held is None else held[1]


def call_cost(call: Call) -> Cost:
    """A request's dollars and where the figure came from, or two Nones if it has no price.

    Solved rates are what Claude Code billed, so they price only its own calls:
    another agent running the same model pays someone else.
    """
    if (rate := _reconciled_rate(call.source, call.model)) is not None:
        return call.weight * rate / 1e6, CostSource.RECONCILED
    if (estimate := catalog_cost(call)) is not None:
        return estimate, CostSource.ESTIMATED
    return None, None


def calls_cost(calls: Iterable[Call]) -> Cost:
    """The dollars of some requests together, as :func:`costs_total` sums them."""
    return costs_total(map(call_cost, calls))


def costs_total(costs: Iterable[Cost]) -> Cost:
    """The sum of the known costs, or two Nones if there are costs and none is known.

    The sum is reconciled only if every cost is. One that leaves out an unknown
    cost is too low, so it is an estimate. No costs at all come to zero.
    """
    costs = list(costs)
    known = [dollars for dollars, _ in costs if dollars is not None]
    if not costs:
        return 0.0, None
    if not known:
        return None, None
    exact = all(source is CostSource.RECONCILED for _, source in costs)
    return sum(known), CostSource.RECONCILED if exact else CostSource.ESTIMATED


# ------------------------------------------------------------------------ audit


@dataclasses.dataclass(frozen=True, slots=True)
class Reconciliation:
    """One closed session compared with Claude's billed total."""

    session: str
    observed: float
    billed: float
    fanout: bool

    @property
    def unseen(self) -> float:
        """Percent of billed tokens absent from the transcript."""
        return 100 * (self.billed - self.observed) / self.billed


def transcripts_audit() -> list[Reconciliation]:
    """Return closed Claude sessions with billed totals."""
    found = []
    for path in sorted(CLAUDE_ROOT.glob("*/*.jsonl")):
        observed, billed, fanout = _reconcile(path)
        if billed > 0:
            found.append(Reconciliation(path.stem, observed, billed, fanout))
    return found


# -------------------------------------------------------------------- internals


def _growths(items: Sequence[Call]) -> Iterator[Growth]:
    """Every positive growth step across a session's threads.

    Threads can overlap in wall time (a compaction, or Codex's side threads
    under one session id), so each step is its own interval: a tool result
    is matched to the thread it actually ran in, not every overlapping one.
    """
    for strand in calls_threads(items):
        for index, (previous, call) in enumerate(itertools.pairwise(strand)):
            growth = call.prefix - previous.prefix - previous.usage.output
            if growth > 0:
                rereads = len(strand) - index - 2
                yield Growth(previous.at, call.at, growth, rereads, call.source, call.model)


def _assign(steps: Sequence[Growth], series: Sequence[Tooling]) -> list[list[Tooling]]:
    """Credit each tool result to the narrowest containing step, not every overlapping one."""
    between: list[list[Tooling]] = [[] for _ in steps]
    for event in series:
        best = None
        for index, step in enumerate(steps):
            if step.start < event.at <= step.end and (
                best is None or step.end - step.start < steps[best].end - steps[best].start
            ):
                best = index
        if best is not None:
            between[best].append(event)
    return between


def _shares(between: Sequence[Tooling], growth: float) -> Iterator[tuple[str, float]]:
    """Split one growth step among intervening tools by result size."""
    if not between:
        yield PROMPT, growth
        return
    total = sum(max(event.size, 1) for event in between)
    for event in between:
        yield event.name, growth * max(event.size, 1) / total


def _sessions_of(tooling: Iterable[Tooling]) -> dict[str, list[Tooling]]:
    """Group tool results by session and sort them by time."""
    grouped: dict[str, list[Tooling]] = collections.defaultdict(list)
    for event in tooling:
        grouped[event.session].append(event)
    for group in grouped.values():
        group.sort(key=lambda e: e.at)
    return dict(grouped)


def _epoch() -> int:
    """The current TTL-wide span of time. Rates are solved once in each."""
    return int(time.time() // RATES_TTL)


def _solve_rates() -> Mapping[str, tuple[float, int]]:
    """Return the disk cache's rates if it is fresh. Otherwise scan every transcript."""
    if (cached := _cached_rates()) is not None:
        return cached
    pools: dict[str, list[float]] = collections.defaultdict(lambda: [0.0, 0.0, 0.0])
    for path in CLAUDE_ROOT.glob("*/*.jsonl"):
        observed, billed, fanout = _reconcile(path)
        if fanout or billed <= 0 or observed <= 0 or abs(billed - observed) / billed > 0.10:
            continue
        for model, weight, cost in _billed_models(path):
            pool = pools[model]
            pool[0] += cost
            pool[1] += weight
            pool[2] += 1
    solved = {m: (1e6 * p[0] / p[1], int(p[2])) for m, p in pools.items() if p[1] > 0}
    _save_rates(solved)
    return solved


def _reconciled_rate(source: Source, model: str) -> float | None:
    """Solved dollars per weighted megatoken, for Claude Code's own calls only."""
    if source != Source.CLAUDE or model not in (solved := rates_solved()):
        return None
    return solved[model][0]


def _cache_cost(source: Source, model: str, written: float, read: float) -> Cost:
    """The cost of tokens written to the five-minute cache, and of tokens read from it.

    At list price, use the model's own cache multiples. A weight counts a read
    at 0.1 of the input price, twice what many current models charge.
    """
    if (rate := _reconciled_rate(source, model)) is not None:
        weight = CACHE_WRITE_WEIGHT * written + CACHE_READ_WEIGHT * read
        return weight * rate / 1e6, CostSource.RECONCILED
    if (spec := burn_model_spec(model)) is None:
        return None, None
    units = spec.cache_write_5m_mult * written + spec.cache_read_mult * read
    return units * spec.input_per_mtok / 1e6, CostSource.ESTIMATED


def _cached_rates() -> Mapping[str, tuple[float, int]] | None:
    """Load a fresh, valid cached rate calculation."""
    try:
        if time.time() - RATES_CACHE.stat().st_mtime >= RATES_TTL:
            return None
        stored = json.loads(RATES_CACHE.read_text())
        return {k: (float(v[0]), int(v[1])) for k, v in stored.items()}
    except (OSError, ValueError, TypeError, IndexError, KeyError):
        return None  # Recalculate missing or invalid data.


def _save_rates(solved: Mapping[str, tuple[float, int]]) -> None:
    """Save rates through a temporary file."""
    try:
        RATES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        scratch = RATES_CACHE.with_suffix(f".{os.getpid()}.tmp")
        scratch.write_text(json.dumps(solved))
        scratch.replace(RATES_CACHE)
    except OSError:
        pass  # The cache is optional.


def _reconcile(path: pathlib.Path) -> tuple[float, float, bool]:
    """Return observed tokens, billed tokens, and fan-out status.

    The billed total covers the session's subagents, whose requests live in
    their own files under ``<session>/subagents/``; observed counts them too.
    """
    billed = 0.0
    fanout = False
    observed: dict[str, float] = {}
    files = [path, *_subagents(path)]
    for record in itertools.chain.from_iterable(map(transcript_records, files)):
        if record.get("type") == "cost-state":
            # Observed usage below is weighed the same way, without the one-hour
            # price: this compares token counts, not dollars.
            billed = sum(usage.weight for _, usage, _, _ in _cost_state(record))
            continue
        if record.get("type") != "assistant":
            continue
        message = record.get("message") or {}
        usage = message.get("usage")
        if not usage or message.get("model") in (None, "<synthetic>"):
            continue
        fanout = fanout or any(
            isinstance(b, dict) and b.get("name") in FANOUT_TOOLS
            for b in message.get("content") or []
        )
        if message.get("id") is None and record.get("requestId") is None:
            continue  # Nothing to tell this call from any other.
        # A call spans several records; the last one carries its final usage.
        observed[f"{message.get('id')}|{record.get('requestId')}"] = claude_usage(usage).weight
    return sum(observed.values()), billed, fanout


def _subagents(path: pathlib.Path) -> list[pathlib.Path]:
    """The subagent transcripts that belong to one main transcript."""
    return sorted(path.with_suffix("").glob("subagents/**/*.jsonl"))


def _billed_models(path: pathlib.Path) -> Iterator[tuple[str, float, float]]:
    """Per-model tokens/dollars from the final cost-state record; checkpoints replace, not add."""
    final = None
    for record in transcript_records(path):
        if record.get("type") == "cost-state":
            final = record
    if final is None:
        return
    for model, usage, cache_1h, cost in _cost_state(final):
        # Weigh as Call.weight does, or a rate times a call's weight would
        # charge the one-hour premium twice.
        weight = usage_weight(usage, cache_1h)
        if weight > 0 and cost > 0:
            yield model, weight, cost


def _cost_state(record: dict) -> Iterator[tuple[str, Usage, int, float]]:
    """Each model's billed usage, its one-hour cache writes, and its dollars."""
    for model, usage in (record.get("modelUsage") or {}).items():
        billed = Usage(
            input=usage.get("inputTokens") or 0,
            cache_write=usage.get("cacheCreationInputTokens") or 0,
            cache_read=usage.get("cacheReadInputTokens") or 0,
            output=usage.get("outputTokens") or 0,
        )
        cache_1h = usage.get("cacheCreationEphemeral1hInputTokens") or 0
        yield model, billed, cache_1h, usage.get("costUSD") or 0.0
