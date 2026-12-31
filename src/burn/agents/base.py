"""What burn needs to know about an agent, and the few helpers that agents share.

A :class:`Harness` finds and parses an agent's transcripts. An :class:`Account`
asks for its quota, for an agent whose transcripts do not hold it. Each agent's
module is self-contained: what its parser remembers between reads is its own
type, which nothing else looks into.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import threading
import typing
from collections.abc import Iterable, Iterator

from ..model import Call, Quota, Reading, Source, Tooling

__all__ = ["Account", "AgentStyle", "Fragment", "Harness", "QuotaUnavailable"]

# Tool calls one file may hold unanswered. An interrupted call never gets its
# result; past this many, forget the oldest. Far above any real parallel batch.
MAX_PENDING = 1024

# Quota window groups, shortest first.
GROUPS = ("session", "weekly", "monthly")


@dataclasses.dataclass(frozen=True, slots=True)
class Fragment:
    """Data parsed from one batch of appended lines."""

    calls: tuple[tuple[str, Call], ...] = ()  # Each under a tag unique to the request.
    fanout: tuple[str, ...] = ()  # Tags of the calls that started subagents.
    tools: tuple[Tooling, ...] = ()
    # Quota windows, for a harness that writes them into its transcripts, and
    # the time of the record that held them.
    limits: tuple[Quota, ...] = ()
    limits_at: float = 0.0


@dataclasses.dataclass(frozen=True, slots=True)
class AgentStyle:
    """How a screen shows one agent. Plain data: agents draw nothing."""

    label: str
    color: str
    # The quota scope always shown, and not named because the label implies it.
    # Any other scope is shown once it has been used. None: show every window.
    primary: str | None = None
    # With no quota data, what to say, and whether to say it only when the agent
    # has sessions. None: estimate the five-hour block from the transcripts.
    unread: str | None = None
    optional: bool = False


class Harness[T](typing.Protocol):
    """Finds and parses one agent's transcripts.

    ``T`` is what the parser must remember between two reads of one file.
    """

    @property
    def source(self) -> Source: ...

    @property
    def style(self) -> AgentStyle: ...

    def discover(self, horizon: float) -> Iterable[pathlib.Path]:
        """The transcripts changed since ``horizon``."""
        ...

    def seed(self, path: pathlib.Path) -> T:
        """The state in which to start reading a file."""
        ...

    def parse(self, lines: Iterable[str], carry: T) -> Fragment:
        """Parse appended lines. Advances ``carry`` in place and touches nothing else."""
        ...


class Account(typing.Protocol):
    """Asks one agent's account for its quota. When to ask is not its concern."""

    @property
    def source(self) -> Source: ...

    @property
    def timeout(self) -> float:
        """The longest one request may take, in seconds."""
        ...

    def fetch(self, cancel: threading.Event) -> Reading | None:
        """Ask once and return the answer, or None if this machine has no such account.

        Raise :class:`QuotaUnavailable` if there is no answer. Once ``cancel``
        is set, end any process this started and raise anything, promptly.
        """
        ...


class QuotaUnavailable(Exception):
    """An account gave no quota data. ``retry_after`` is the wait it asked for, in seconds."""

    def __init__(self, reason: str, retry_after: float = 0.0) -> None:
        super().__init__(reason)
        self.retry_after = retry_after


def files_changed(
    root: pathlib.Path, patterns: Iterable[str], horizon: float
) -> Iterator[pathlib.Path]:
    """Files under ``root`` matching any pattern and modified since ``horizon``."""
    for pattern in patterns:
        for path in root.glob(pattern):
            try:
                if path.stat().st_mtime >= horizon:
                    yield path
            except OSError:
                continue


def lines_records(lines: Iterable[str]) -> Iterator[dict]:
    """Every JSON object among ``lines``. Skip whatever else is there."""
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            yield record


def call_merged(known: Call, later: Call) -> Call:
    """One call written as several records: the later record's usage wins.

    Claude Code writes a record per content block, each repeating the usage.
    In subagent transcripts the early records carry a partial output count;
    only the last one is final. Keep the first record's time and prompt.
    """
    return dataclasses.replace(
        later, at=known.at, prompt=known.prompt, fanout=known.fanout or later.fanout
    )


def expect_result(pending: dict[str, str], call_id: str | None, name: str | None) -> None:
    """Hold a tool call until its result arrives. Drop the oldest past the cap.

    Skip a malformed call: with no id or name, no result can match it.
    """
    if call_id is None or not name:
        return
    pending[call_id] = name
    while len(pending) > MAX_PENDING:
        del pending[next(iter(pending))]


def group_rank(group: str) -> int:
    """Where a quota window group sorts: shortest first, unknown ones last."""
    return GROUPS.index(group) if group in GROUPS else len(GROUPS)
