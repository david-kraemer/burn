"""Hold what the transcripts say, reading each file only once.

Reading is split in three so that a slow read can run on another thread while
one thread owns the store. :meth:`MemoryStore.plan_read` captures where each
file was left. :func:`read_batch` reads from there and returns what it found; it
sees the plan, never the store. :meth:`MemoryStore.apply` commits the batch.
:meth:`MemoryStore.sync` does all three at once.
"""

from __future__ import annotations

import copy
import dataclasses
import pathlib
import time
import types
import typing
from collections.abc import Iterable, Mapping

from .adapters import HARNESSES
from .adapters.base import Fragment, HarnessAdapter, call_merged
from .model import Call, Reading, Snapshot, Source, Tooling

__all__ = ["MemoryStore", "StoredData", "TranscriptStore"]


@dataclasses.dataclass(frozen=True, slots=True)
class StoredData:
    """Every call and tool result held, oldest first, as of one read."""

    at: float
    calls: tuple[Call, ...] = ()
    tools: tuple[Tooling, ...] = ()
    # The newest quota data found inside the transcripts, by agent.
    inline_quotas: Mapping[Source, Reading] = types.MappingProxyType({})

    def snapshot(self, quotas: Mapping[Source, Reading] = types.MappingProxyType({})) -> Snapshot:
        """This data with the accounts' ``quotas`` beside it, in agent order."""
        known = {**quotas, **self.inline_quotas}
        ordered = {source: known[source] for source in Source if source in known}
        return Snapshot(at=self.at, calls=self.calls, tools=self.tools, quotas=ordered)


class TranscriptStore(typing.Protocol):
    """What keeps the transcripts' contents between reads."""

    def plan_read(self, window: int) -> ReadPlan:
        """Where to resume in each file, to cover the last ``window`` minutes."""
        ...

    def apply(self, batch: ReadBatch) -> StoredData:
        """Commit what was read, and return everything held."""
        ...

    def sync(self, window: int) -> StoredData:
        """Read what is new and return everything held: at least ``window`` minutes."""
        ...


class MemoryStore:
    """A :class:`TranscriptStore` in memory. One thread owns it."""

    def __init__(self, harnesses: Iterable[HarnessAdapter] | None = None) -> None:
        self._harnesses = tuple(HARNESSES if harnesses is None else harnesses)
        self._cursors: dict[pathlib.Path, Cursor] = {}
        # When a sweep last returned each file. See _forget().
        self._swept: dict[pathlib.Path, float] = {}
        self._calls: dict[str, Call] = {}
        self._tools: list[Tooling] = []
        # Both of the above in time order, or None once either has changed.
        self._ordered: tuple[tuple[Call, ...], tuple[Tooling, ...]] | None = None
        self._inline: dict[Source, Reading] = {}
        # Calls and tools older than this were forgotten; every later one is held.
        self._cutoff = 0.0
        # Batches applied. A plan is good for the state it was made from only.
        self._applied = 0

    def plan_read(self, window: int) -> ReadPlan:
        now = time.time()
        span = max(window, 300) * 60
        # A wider window reaches calls already forgotten, in files whose offsets
        # have moved past them. Read every file again from the start.
        rewind = now - span < self._cutoff
        return ReadPlan(
            at=now,
            span=span,
            rewind=rewind,
            harnesses=self._harnesses,
            cursors=types.MappingProxyType({} if rewind else dict(self._cursors)),
            after=self._applied,
        )

    def apply(self, batch: ReadBatch) -> StoredData:
        plan = batch.plan
        if plan.after != self._applied:
            raise ValueError("another batch was applied since this read was planned")
        self._applied += 1
        if plan.rewind:
            self._rewind()
        for path in batch.swept:
            self._swept[path] = plan.at
        for read in batch.reads:
            self._cursors[read.path] = read.cursor
            self._absorb(read.source, read.fragment)
        # Retain double the window, so one widen ("+") needs no re-read.
        self._forget(plan.at - plan.span * 2)
        calls, tools = self._in_order()
        return StoredData(plan.at, calls, tools, types.MappingProxyType(dict(self._inline)))

    def sync(self, window: int) -> StoredData:
        return self.apply(read_batch(self.plan_read(window)))

    def _in_order(self) -> tuple[tuple[Call, ...], tuple[Tooling, ...]]:
        """Return held calls and tools by time. Sort only after a change."""
        if self._ordered is None:
            self._ordered = (
                tuple(sorted(self._calls.values(), key=lambda c: c.at)),
                tuple(sorted(self._tools, key=lambda t: t.at)),
            )
        return self._ordered

    def _absorb(self, source: Source, fragment: Fragment) -> None:
        if fragment.calls or fragment.fanout or fragment.tools:
            self._ordered = None
        for tag, call in fragment.calls:
            known = self._calls.get(tag)
            self._calls[tag] = call if known is None else call_merged(known, call)
        for tag in fragment.fanout:
            if (call := self._calls.get(tag)) and not call.fanout:
                self._calls[tag] = dataclasses.replace(call, fanout=True)
        self._tools.extend(fragment.tools)
        held = self._inline.get(source)
        if fragment.limits and (held is None or fragment.limits_at > held.at):
            self._inline[source] = Reading(at=fragment.limits_at, windows=fragment.limits)

    def _forget(self, cutoff: float) -> None:
        """Drop calls and tools older than ``cutoff``, and files idle since then.

        A file last swept before the cutoff holds only records older than the
        cutoff, whatever its mtime says. If it grows again it is read from the
        start, and what was counted before is forgotten again, not counted twice.
        """
        calls = {tag: c for tag, c in self._calls.items() if c.at >= cutoff}
        tools = [t for t in self._tools if t.at >= cutoff]
        if len(calls) < len(self._calls) or len(tools) < len(self._tools):
            self._calls, self._tools, self._ordered = calls, tools, None
        for path in [path for path, at in self._swept.items() if at < cutoff]:
            del self._swept[path]
            self._cursors.pop(path, None)
        self._cutoff = max(self._cutoff, cutoff)

    def _rewind(self) -> None:
        """Drop everything read, before the batch that read each file over.

        Re-reading only some files would add their retained tools twice.
        """
        self._cursors.clear()
        self._swept.clear()
        self._calls.clear()
        self._tools.clear()
        self._ordered = None
        self._cutoff = 0.0


# --------------------------------------------------------------------- reading


@dataclasses.dataclass(frozen=True, slots=True)
class Cursor:
    """How far one file has been read, and its adapter's parse state there.

    The state belongs to the adapter. Copy it before parsing: another plan may
    hold the same cursor.
    """

    offset: int
    carry: typing.Any


@dataclasses.dataclass(frozen=True, slots=True)
class ReadPlan:
    """What to read, fixed when it was made. Safe to hand to another thread."""

    at: float
    span: float  # seconds the window covers
    rewind: bool  # read every file from the start, and drop what is held
    harnesses: tuple[HarnessAdapter, ...]
    cursors: Mapping[pathlib.Path, Cursor]
    after: int  # the batches applied before this plan


@dataclasses.dataclass(frozen=True, slots=True)
class FileRead:
    """What one file had to add, and where it was left."""

    path: pathlib.Path
    source: Source
    cursor: Cursor
    fragment: Fragment


@dataclasses.dataclass(frozen=True, slots=True)
class ReadBatch:
    """Everything one read found. Changes nothing until a store applies it."""

    plan: ReadPlan
    swept: tuple[pathlib.Path, ...]  # Every file seen, with or without news.
    reads: tuple[FileRead, ...]


def read_batch(plan: ReadPlan) -> ReadBatch:
    """Read and parse what each transcript gained since the plan's cursors."""
    horizon = plan.at - plan.span - 3600
    seen = [(harness, path) for harness in plan.harnesses for path in harness.discover(horizon)]
    found = (_appended(harness, path, plan.cursors.get(path)) for harness, path in seen)
    return ReadBatch(
        plan=plan,
        swept=tuple(path for _, path in seen),
        reads=tuple(read for read in found if read is not None),
    )


# -------------------------------------------------------------------- internals


def _appended(
    harness: HarnessAdapter, path: pathlib.Path, known: Cursor | None
) -> FileRead | None:
    """Read one file from its cursor. Return None if it has nothing new."""
    rewritten = known is not None and _rewritten(path, known.offset)
    # Start a rewritten file over with a fresh carry, so that the old content's
    # state does not bleed into the new.
    fresh = known is None or rewritten
    start = Cursor(0, harness.seed(path)) if fresh else known
    lines, offset = _tail(path, start.offset)
    if not lines:
        return FileRead(path, harness.source, start, Fragment()) if rewritten else None
    carry = copy.deepcopy(start.carry)
    fragment = harness.parse(lines, carry)
    return FileRead(path, harness.source, Cursor(offset, carry), fragment)


def _rewritten(path: pathlib.Path, offset: int) -> bool:
    """Whether ``path`` has shrunk below ``offset`` (rewritten or rotated)."""
    try:
        return path.stat().st_size < offset
    except OSError:
        return False


def _tail(path: pathlib.Path, offset: int) -> tuple[list[str], int]:
    """Read complete lines after ``offset`` and return the new offset."""
    try:
        # A file that shrinks after the _rewritten() check waits for the next read.
        if path.stat().st_size <= offset:
            return [], offset
        with path.open("rb") as handle:
            handle.seek(offset)
            blob = handle.read()
    except OSError:
        return [], offset
    end = blob.rfind(b"\n")
    if end < 0:  # Wait for the rest of a partial line.
        return [], offset
    # Split on "\n" only: str.splitlines() also breaks on other separators
    # legal inside a JSON string, which would corrupt a record containing one.
    return blob[:end].decode("utf-8", "replace").split("\n"), offset + end + 1
