"""What a provider adapter is, and the few helpers that adapters share.

A provider has up to two adapters. A :class:`HarnessAdapter` finds and parses
its transcripts. A :class:`QuotaAdapter` asks its account for quota data. Each
provider's module is self-contained: the state that one parser carries between
reads is that module's own type, which nothing else looks into.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import typing
from collections.abc import Iterable, Iterator

from ..background import Stop
from ..model import Call, Quota, Reading, Source, Tooling

__all__ = ["HarnessAdapter", "QuotaAdapter"]

# Tool calls one file may hold unanswered. An interrupted call never gets its
# result; past this many, forget the oldest. Far above any real parallel batch.
MAX_PENDING = 1024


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
    """How a screen shows one agent. Plain data: adapters draw nothing."""

    label: str
    color: str
    # The quota scope always shown, and not named because the label implies it.
    # Any other scope is shown once it has been used. None: show every window.
    primary: str | None = None
    # With no quota data, what to say, and whether to say it only when the agent
    # has sessions. None: estimate the five-hour block from the transcripts.
    unread: str | None = None
    optional: bool = False


class HarnessAdapter[Carry](typing.Protocol):
    """Finds and parses one agent's transcripts.

    ``Carry`` is what the parser must remember between two reads of one file.
    """

    @property
    def source(self) -> Source: ...

    @property
    def style(self) -> AgentStyle: ...

    def discover(self, horizon: float) -> Iterable[pathlib.Path]:
        """The transcripts changed since ``horizon``."""
        ...

    def seed(self, path: pathlib.Path) -> Carry:
        """The state in which to start reading a file."""
        ...

    def parse(self, lines: Iterable[str], carry: Carry) -> Fragment:
        """Parse appended lines. Advances ``carry`` in place and touches nothing else."""
        ...


class QuotaAdapter(typing.Protocol):
    """Asks one agent's account for its quota windows."""

    @property
    def source(self) -> Source: ...

    @property
    def timeout(self) -> float:
        """The longest one request may take, in seconds."""
        ...

    def cached(self) -> Reading | None:
        """The last reading any process saved, at once. Pending if its values are stale."""
        ...

    def poll(self, stop: Stop | None = None) -> Reading | None:
        """The cached reading, or a new one if it is due and no other process is asking.

        Once ``stop`` is set, end the processes this started and return.
        """
        ...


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
