"""Immutable records used by the views."""

from __future__ import annotations

import dataclasses
import enum
import itertools
import time
import types
from collections.abc import Iterable, Mapping

__all__ = [
    "Call",
    "CostSource",
    "Credits",
    "Quota",
    "Reading",
    "Row",
    "Snapshot",
    "Source",
    "Spend",
    "Tooling",
    "Usage",
]

# Weights are relative to one input token; raw sums overstate cost.
CACHE_WRITE_WEIGHT = 1.25  # five-minute lifetime
CACHE_1H_WRITE_WEIGHT = 2.0
CACHE_READ_WEIGHT = 0.1
OUTPUT_WEIGHT = 5.0

BLOCK = 300 * 60  # Claude Code's rolling quota block, in seconds
CACHE_TTL = 5 * 60  # short cache lifetime, in seconds


class Source(enum.StrEnum):
    """The agent a transcript came from. The value is its short display key."""

    CLAUDE = "cc"
    CODEX = "cx"
    ANTIGRAVITY = "ag"


class CostSource(enum.StrEnum):
    """Where a dollar figure came from."""

    RECONCILED = "reconciled"  # Solved from the cost-state records Claude Code bills by.
    ESTIMATED = "estimated"  # Tokens at the provider's list price.


FANOUT_TOOLS = frozenset({"Task", "Agent", "Workflow", "invoke_subagent", "run_workflow", "swarm"})


@dataclasses.dataclass(frozen=True, slots=True)
class Usage:
    """One request's four billed token classes."""

    input: int = 0
    cache_write: int = 0
    cache_read: int = 0
    output: int = 0

    @property
    def prefix(self) -> int:
        """Tokens sent as input, including cached tokens."""
        return self.input + self.cache_write + self.cache_read

    @property
    def weight(self) -> float:
        """Input-token equivalents, with every cache write at the five-minute price."""
        return (
            self.input
            + CACHE_WRITE_WEIGHT * self.cache_write
            + CACHE_READ_WEIGHT * self.cache_read
            + OUTPUT_WEIGHT * self.output
        )

    def __add__(self, other: Usage) -> Usage:
        return Usage(
            self.input + other.input,
            self.cache_write + other.cache_write,
            self.cache_read + other.cache_read,
            self.output + other.output,
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Call:
    """One API request from any agent."""

    at: float
    source: Source
    session: str
    project: str
    model: str
    usage: Usage = Usage()
    thinking: int = 0
    cache_5m: int = 0
    cache_1h: int = 0
    prompt: str = ""
    fanout: bool = False
    sidechain: bool = False  # Made by a subagent, not the session's main thread.
    # The session that started this one, for an agent whose subagents have their own.
    parent_session_id: str | None = None

    @property
    def prefix(self) -> int:
        return self.usage.prefix

    @property
    def weight(self) -> float:
        """Input-token equivalents, with one-hour cache writes at their own price."""
        return usage_weight(self.usage, self.cache_1h)


@dataclasses.dataclass(frozen=True, slots=True)
class Tooling:
    """A tool result returned to a conversation."""

    at: float
    session: str
    name: str
    size: int


@dataclasses.dataclass(frozen=True, slots=True)
class Quota:
    """One quota window of an agent's account."""

    name: str
    group: str
    used_percent: float
    resets_at: float | None = None
    scope: str | None = None  # Optional model name for this window.
    active: bool = False  # True when this window controls the account.


@dataclasses.dataclass(frozen=True, slots=True)
class Spend:
    """Extra-usage credits used against a cap. Values use major currency units."""

    used: float
    cap: float

    @property
    def used_percent(self) -> float:
        return 100 * self.used / self.cap if self.cap else 0.0


@dataclasses.dataclass(frozen=True, slots=True)
class Credits:
    """A prepaid credit balance with no cap, as Antigravity reports it."""

    remaining: int


@dataclasses.dataclass(frozen=True, slots=True)
class Reading:
    """Reported quota data, or its window shape while values are pending."""

    at: float
    windows: tuple[Quota, ...] = ()
    spend: Spend | None = None
    credits: Credits | None = None
    # Draw the last known windows while values are pending.
    pending: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class Snapshot:
    """Data read from disk at one point in time."""

    at: float = dataclasses.field(default_factory=time.time)
    calls: tuple[Call, ...] = ()
    tools: tuple[Tooling, ...] = ()
    # Quota data per agent. Account-wide: no agent or time filter narrows it.
    quotas: Mapping[Source, Reading] = dataclasses.field(
        default_factory=lambda: types.MappingProxyType({})
    )

    def __post_init__(self) -> None:
        # Copy and freeze whatever mapping was passed, so no caller can mutate it.
        object.__setattr__(self, "quotas", types.MappingProxyType(dict(self.quotas)))

    def since(self, seconds: float) -> Snapshot:
        """Return data from the last ``seconds``."""
        cutoff = self.at - seconds
        return dataclasses.replace(
            self,
            calls=tuple(c for c in self.calls if c.at >= cutoff),
            tools=tuple(t for t in self.tools if t.at >= cutoff),
        )

    def from_agent(self, source: Source | None) -> Snapshot:
        """Return data for ``source``, or all data when it is None."""
        if source is None:
            return self
        sessions = {c.session for c in self.calls if c.source == source}
        return dataclasses.replace(
            self,
            calls=tuple(c for c in self.calls if c.source == source),
            tools=tuple(t for t in self.tools if t.session in sessions),
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Row:
    """One session summarized for the table."""

    source: Source
    session: str
    parent_session_id: str | None
    project: str
    model: str
    ctx: int
    cache: float
    input: int
    cache_write: int
    cache_read: int
    output: int
    cache_5m: int
    cache_1h: int
    think: int
    weight: float
    rate: float
    cost: float | None
    cost_source: CostSource | None
    calls: int
    first: float
    last: float
    fanout: bool

    @property
    def key(self) -> str:
        """Row key: session id alone collides across a session's projects."""
        return f"{self.source}|{self.session}|{self.project}"


def usage_weight(usage: Usage, cache_1h: int) -> float:
    """Weigh usage of which ``cache_1h`` written tokens went to the one-hour cache.

    ``cache_1h`` is part of ``usage.cache_write``, so a larger or negative value
    is malformed.
    """
    long_write = max(0, min(cache_1h, usage.cache_write))
    return usage.weight + (CACHE_1H_WRITE_WEIGHT - CACHE_WRITE_WEIGHT) * long_write


def calls_compactions(calls: Iterable[Call]) -> int:
    """Count context compactions."""
    return sum(1 for a, b in itertools.pairwise(calls) if b.prefix < a.prefix * 0.7)


def calls_threads(calls: Iterable[Call]) -> list[list[Call]]:
    """Split interleaved calls into separately growing conversations."""
    open_: list[list[Call]] = []
    for call in calls:
        fits = [t for t in open_ if t[-1].prefix <= call.prefix]
        if fits:
            max(fits, key=lambda t: t[-1].prefix).append(call)
        else:
            open_.append([call])
    return open_
