"""Hold what the transcripts say, reading each file only once."""

from __future__ import annotations

import dataclasses
import os
import pathlib
import time
import types
import typing
from collections.abc import Iterable, Mapping

from .agents import HARNESSES, Fragment, Harness
from .agents.base import call_merged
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

    def __post_init__(self) -> None:
        frozen = types.MappingProxyType(dict(self.inline_quotas))
        object.__setattr__(self, "inline_quotas", frozen)

    def snapshot(self, quotas: Mapping[Source, Reading] = types.MappingProxyType({})) -> Snapshot:
        """This data with the accounts' ``quotas`` beside it, in agent order."""
        known = {**quotas, **self.inline_quotas}
        ordered = {source: known[source] for source in Source if source in known}
        return Snapshot(at=self.at, calls=self.calls, tools=self.tools, quotas=ordered)


class TranscriptStore(typing.Protocol):
    """What keeps the transcripts' contents between reads."""

    def sync(self, window: int) -> StoredData:
        """Read what is new and return everything held: at least ``window`` minutes."""
        ...


class MemoryStore:
    """A :class:`TranscriptStore` in memory.

    Any thread may call :meth:`sync`, but only one at a time. What it returns
    is immutable, and stays as it was through later calls.
    """

    def __init__(self, harnesses: Iterable[Harness] | None = None) -> None:
        self._harnesses = tuple(HARNESSES if harnesses is None else harnesses)
        self._files: dict[pathlib.Path, Position] = {}
        self._calls: dict[str, Call] = {}
        self._tools: list[Tooling] = []
        # Both of the above in time order, or None once either has changed.
        self._ordered: tuple[tuple[Call, ...], tuple[Tooling, ...]] | None = None
        self._inline: dict[Source, Reading] = {}
        # Calls and tools older than this were forgotten; every later one is held.
        self._cutoff = 0.0

    def sync(self, window: int) -> StoredData:
        now = time.time()
        span = max(window, 300) * 60
        if now - span < self._cutoff:
            self._rewind()
        for harness in self._harnesses:
            for path in harness.discover(now - span - 3600):
                if path not in self._files:
                    self._files[path] = Position(harness.seed(path))
                position = self._files[path]
                position.swept_at = now
                lines, start, end = _appended_lines(path, position.offset)
                if start < position.offset:
                    # Rewritten. The old content's state must not reach the new.
                    position.carry = harness.seed(path)
                position.offset = end
                if lines:
                    self._absorb(harness.source, harness.parse(lines, position.carry))
        # Retain double the window, so one widen ("+") needs no re-read.
        self._forget(now - span * 2)
        calls, tools = self._in_order()
        return StoredData(now, calls, tools, self._inline)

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
        self._files = {path: p for path, p in self._files.items() if p.swept_at >= cutoff}
        self._cutoff = max(self._cutoff, cutoff)

    def _rewind(self) -> None:
        """Drop everything read, to read every file again from the start.

        A wider window reaches calls already forgotten, in files read past
        them. Re-reading only some files would add their retained tools twice.
        """
        self._files.clear()
        self._calls.clear()
        self._tools.clear()
        self._ordered = None
        self._cutoff = 0.0


# -------------------------------------------------------------------- internals


@dataclasses.dataclass(slots=True)
class Position:
    """How far one file has been read, and what its parser remembers there."""

    carry: typing.Any  # The harness's own type. Only its parse() looks inside.
    offset: int = 0
    swept_at: float = 0.0  # When a sweep last returned the file. See _forget().


def _appended_lines(path: pathlib.Path, offset: int) -> tuple[list[str], int, int]:
    """Return a file's whole lines past ``offset``, and where they start and end.

    A file shorter than ``offset`` was rewritten or rotated: read it from the start.
    """
    try:
        with path.open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            start = offset if size >= offset else 0
            handle.seek(start)
            blob = handle.read()
    except OSError:
        return [], offset, offset
    end = blob.rfind(b"\n") + 1
    if end == 0:  # Nothing new, or a partial line: wait for the rest.
        return [], start, start
    # Split on "\n" only: str.splitlines() also breaks on other separators
    # legal inside a JSON string, which would corrupt a record containing one.
    return blob[: end - 1].decode("utf-8", "replace").split("\n"), start, start + end
