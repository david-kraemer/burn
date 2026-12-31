"""Read and parse the Claude Code, Codex and Antigravity transcript trees."""

from __future__ import annotations

import asyncio
import collections
import dataclasses
import json
import pathlib
import time
from collections.abc import Callable, Iterable, Iterator

from .format import id_short, iso_epoch, seconds_span
from .model import (
    FANOUT_TOOLS,
    Call,
    Quota,
    Reading,
    Snapshot,
    Source,
    Tooling,
    Usage,
)
from .quota import QUOTA_TTL, ag_reading, ag_shape, quota_reading, quota_shape

__all__ = ["Tailer"]

CLAUDE_ROOT = pathlib.Path.home() / ".claude" / "projects"
CODEX_ROOT = pathlib.Path.home() / ".codex" / "sessions"
AG_ROOT = pathlib.Path.home() / ".gemini" / "antigravity-cli" / "brain"

# Claude Code writes each subagent's conversation to its own file under the
# parent session's directory (``<session>/subagents/[workflows/<id>/]agent-*``).
# Those records carry the parent's sessionId, so they join the parent's row.
# Skipping them misses roughly as much usage as the main transcripts hold.
SUBAGENTS = "*/*/subagents/**/*.jsonl"

TREES = (
    (CLAUDE_ROOT, Source.CLAUDE, "*/*.jsonl"),
    (CLAUDE_ROOT, Source.CLAUDE, SUBAGENTS),
    (CODEX_ROOT, Source.CODEX, "*/*/*/rollout-*.jsonl"),
    # The full transcript, not transcript.jsonl: that one clips tool outputs
    # near 4 KB, which would understate tool sizes.
    (AG_ROOT, Source.ANTIGRAVITY, "*/.system_generated/logs/transcript_full.jsonl"),
)

# Codex windows up to this length are short-term limits; longer ones are weekly.
SESSION_MINUTES = 360

# Tool calls one file may hold unanswered. An interrupted call never gets its
# result; past this many, forget the oldest. Far above any real parallel batch.
MAX_PENDING = 1024


@dataclasses.dataclass(frozen=True, slots=True)
class Fragment:
    """Data parsed from one batch of appended lines."""

    calls: tuple[tuple[str, Call], ...] = ()
    fanout: tuple[str, ...] = ()
    tools: tuple[Tooling, ...] = ()
    # Codex rate-limit windows and the timestamp of the event that held them.
    limits: tuple[Quota, ...] = ()
    limits_at: str = ""


@dataclasses.dataclass(slots=True)
class Carry:
    """Parse state retained between reads of one file."""

    session: str = "?"
    project: str = "?"
    model: str = "?"
    prompt: str = ""
    pending: dict[str, str] = dataclasses.field(default_factory=dict)
    # Codex's running total at its last token_count event. Codex repeats the
    # event with an unchanged total; only a change is a new request.
    total: dict | None = None
    # Antigravity tool names awaiting results. Results carry no call id; they
    # follow their request in order, one per call.
    queue: collections.deque[str] = dataclasses.field(
        default_factory=lambda: collections.deque(maxlen=MAX_PENDING)
    )

    def expect(self, call_id: str | None, name: str | None) -> None:
        """Hold a tool call until its result arrives. Drop the oldest past the cap.

        Skip a malformed call: with no id or name, no result can match it.
        """
        if call_id is None or not name:
            return
        self.pending[call_id] = name
        while len(self.pending) > MAX_PENDING:
            del self.pending[next(iter(self.pending))]


class Tailer:
    """Incremental reader over every transcript tree."""

    def __init__(self, remote: bool = True) -> None:
        self._offsets: dict[pathlib.Path, int] = {}
        self._carry: dict[pathlib.Path, Carry] = {}
        # When a sweep last returned each file. See _forget().
        self._swept: dict[pathlib.Path, float] = {}
        self._calls: dict[str, Call] = {}
        self._tools: list[Tooling] = []
        # Both of the above in time order, or None once either has changed.
        self._ordered: tuple[tuple[Call, ...], tuple[Tooling, ...]] | None = None
        # Calls and tools older than this were forgotten; every later one is held.
        self._cutoff = 0.0
        self._limits: tuple[Quota, ...] = ()
        self._limits_at = ""
        self._remote = remote
        # Requested quota data, per agent with a remote source.
        self._readings: dict[Source, Reading] = {}
        self._polling: dict[Source, asyncio.Task[Reading | None]] = {}
        self._polled: dict[Source, float] = {}

    async def sample(self, window: int, settle: float = 0.0) -> Snapshot:
        """Read new records and return a snapshot.

        Run parsing in a worker thread. ``settle`` sets the maximum wait for
        quota data. If the wait expires, leave the request for the next frame.
        """
        now = time.time()
        span = max(window, 300) * 60
        if now - span < self._cutoff:
            # A wider window reaches calls already forgotten, in files whose
            # offsets have moved past them. Read every file again from the start.
            self._rewind()
        horizon = now - span - 3600
        self._poll(now)
        for path, offset, fragment in await asyncio.to_thread(self._read, now, horizon):
            self._offsets[path] = offset
            self._absorb(fragment)
        if settle and self._polling:
            await asyncio.wait(set(self._polling.values()), timeout=settle)
            self._collect()
        # Retain double the window, so one widen ("+") needs no re-read.
        self._forget(now - span * 2)
        calls, tools = self._in_order()
        return Snapshot(at=now, calls=calls, tools=tools, quotas=self._quotas(now))

    def close(self) -> None:
        """Cancel every active quota poll."""
        for task in self._polling.values():
            task.cancel()
        self._polling.clear()

    def _quotas(self, now: float) -> dict[Source, Reading]:
        """Return every agent's quota data, in agent order."""
        held = dict(self._readings)
        if self._limits:
            held[Source.CODEX] = Reading(at=iso_epoch(self._limits_at) or now, windows=self._limits)
        return {source: held[source] for source in Source if source in held}

    def _poll(self, now: float) -> None:
        """Start or collect quota polls without waiting for them."""
        self._collect()
        if not self._remote:
            return
        # Quota data comes from the network or a subprocess: poll it at the
        # cache interval, less often than transcripts, off the frame's
        # critical path, and for each source on its own schedule.
        for source, reading, shape in _remote_quotas():
            if source in self._polling or now - self._polled.get(source, 0.0) < QUOTA_TTL:
                continue
            if source not in self._readings and (cached := shape()) is not None:
                # Set the meter height from the cached window shape before the
                # first request. Add the values when the request completes.
                self._readings[source] = cached
            self._polled[source] = now
            self._polling[source] = asyncio.create_task(asyncio.to_thread(reading))

    def _collect(self) -> None:
        """Store completed quota polls. Keep the last good reading on failure."""
        for source, task in list(self._polling.items()):
            if not task.done():
                continue
            del self._polling[source]
            if task.cancelled() or task.exception() is not None:
                continue
            # Keep the previous reading after a request failure. A failed
            # request does not prove that quota data is unknown.
            if (taken := task.result()) is not None:
                self._readings[source] = taken

    def _read(self, now: float, horizon: float) -> list[tuple[pathlib.Path, int, Fragment]]:
        found = []
        for path, source in _transcripts(horizon):
            self._swept[path] = now
            stored = self._offsets.get(path, 0)
            if _rewritten(path, stored):
                # _tail() restarts from byte zero; drop the stale Carry so it
                # doesn't bleed into content read from the start.
                self._carry.pop(path, None)
            lines, offset = _tail(path, stored)
            if lines:
                found.append((path, offset, _parse(lines, source, self._carry_for(path, source))))
        return found

    def _carry_for(self, path: pathlib.Path, source: Source) -> Carry:
        if path not in self._carry:
            match source:
                case Source.CODEX:
                    seed = Carry(session=id_short(path.stem[-36:]))
                case Source.ANTIGRAVITY:
                    # brain/<conversation>/.system_generated/logs/transcript_full.jsonl
                    seed = Carry(session=id_short(path.parents[2].name))
                case _:
                    seed = Carry()
            self._carry[path] = seed
        return self._carry[path]

    def _in_order(self) -> tuple[tuple[Call, ...], tuple[Tooling, ...]]:
        """Return held calls and tools by time. Sort only after a change."""
        if self._ordered is None:
            self._ordered = (
                tuple(sorted(self._calls.values(), key=lambda c: c.at)),
                tuple(sorted(self._tools, key=lambda t: t.at)),
            )
        return self._ordered

    def _absorb(self, fragment: Fragment) -> None:
        if fragment.calls or fragment.fanout or fragment.tools:
            self._ordered = None
        for tag, call in fragment.calls:
            known = self._calls.get(tag)
            self._calls[tag] = call if known is None else _merged(known, call)
        for tag in fragment.fanout:
            if (call := self._calls.get(tag)) and not call.fanout:
                self._calls[tag] = dataclasses.replace(call, fanout=True)
        self._tools.extend(fragment.tools)
        if fragment.limits and fragment.limits_at > self._limits_at:
            self._limits, self._limits_at = fragment.limits, fragment.limits_at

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
            self._offsets.pop(path, None)
            self._carry.pop(path, None)
        self._cutoff = max(self._cutoff, cutoff)

    def _rewind(self) -> None:
        """Drop everything read, so the next read starts each file over.

        Re-reading only some files would add their retained tools twice.
        """
        self._offsets.clear()
        self._carry.clear()
        self._swept.clear()
        self._calls.clear()
        self._tools.clear()
        self._ordered = None
        self._cutoff = 0.0


def claude_usage(usage: dict) -> Usage:
    return Usage(
        input=usage.get("input_tokens") or 0,
        cache_write=usage.get("cache_creation_input_tokens") or 0,
        cache_read=usage.get("cache_read_input_tokens") or 0,
        output=usage.get("output_tokens") or 0,
    )


def transcript_records(path: pathlib.Path) -> Iterator[dict]:
    """Yield every record in a file."""
    try:
        with path.open(errors="replace") as handle:
            yield from _decode(handle)
    except OSError:
        return


# -------------------------------------------------------------------- internals


def _remote_quotas() -> tuple[
    tuple[Source, Callable[[], Reading | None], Callable[[], Reading | None]], ...
]:
    """Return each remote quota source with its request and its cached shape.

    Built at call time, so the functions are the module's current ones.
    """
    return (
        (Source.CLAUDE, quota_reading, quota_shape),
        (Source.ANTIGRAVITY, ag_reading, ag_shape),
    )


def _parse(lines: Iterable[str], source: Source, carry: Carry) -> Fragment:
    """Parse one batch of appended lines."""
    match source:
        case Source.CLAUDE:
            reader = _read_claude
        case Source.ANTIGRAVITY:
            reader = _read_antigravity
        case _:
            reader = _read_codex
    return reader(_decode(lines), carry)


def _read_claude(records: Iterable[dict], carry: Carry) -> Fragment:
    """Parse Claude assistant records and merge content blocks."""
    calls: dict[str, Call] = {}
    fanout: list[str] = []
    tools: list[Tooling] = []

    for record in records:
        kind = record.get("type")
        message = record.get("message") or {}
        if kind == "user":
            tools.extend(_claude_results(record, message, carry))
            continue
        if kind != "assistant":
            continue

        tag = f"cc|{message.get('id')}|{record.get('requestId')}"
        usage = message.get("usage")
        model = message.get("model")
        at = iso_epoch(record.get("timestamp"))
        if usage and model and model != "<synthetic>" and at is not None:
            creation = usage.get("cache_creation") or {}
            details = usage.get("output_tokens_details") or {}
            call = Call(
                at=at,
                source=Source.CLAUDE,
                session=id_short(record.get("sessionId") or "?"),
                project=pathlib.Path(record.get("cwd") or "?").name,
                model=model,
                usage=claude_usage(usage),
                thinking=details.get("thinking_tokens") or 0,
                cache_5m=creation.get("ephemeral_5m_input_tokens") or 0,
                cache_1h=creation.get("ephemeral_1h_input_tokens") or 0,
                prompt=carry.prompt,
                sidechain=bool(record.get("isSidechain")),
            )
            calls[tag] = _merged(calls[tag], call) if tag in calls else call
        for block in _blocks(message):
            if block.get("type") == "tool_use":
                carry.expect(block.get("id"), block.get("name"))
                if block.get("name") in FANOUT_TOOLS:
                    fanout.append(tag)
    return Fragment(calls=tuple(calls.items()), fanout=tuple(fanout), tools=tuple(tools))


def _merged(known: Call, later: Call) -> Call:
    """One call written as several records: the later record's usage wins.

    Claude Code writes a record per content block, each repeating the usage.
    In subagent transcripts the early records carry a partial output count;
    only the last one is final. Keep the first record's time and prompt.
    """
    return dataclasses.replace(
        later, at=known.at, prompt=known.prompt, fanout=known.fanout or later.fanout
    )


def _claude_results(record: dict, message: dict, carry: Carry) -> Iterator[Tooling]:
    """Parse tool results and user text from one ``user`` record."""
    content = message.get("content")
    if isinstance(content, str):
        if content.strip():
            carry.prompt = content
        return
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "tool_result":
            name = carry.pending.pop(block.get("tool_use_id"), None)
            if name:
                yield Tooling(
                    at=iso_epoch(record.get("timestamp")) or 0.0,
                    session=id_short(record.get("sessionId") or "?"),
                    name=name,
                    size=len(json.dumps(block.get("content") or "")),
                )
        elif block.get("type") == "text" and (block.get("text") or "").strip():
            carry.prompt = block["text"]


def _read_codex(records: Iterable[dict], carry: Carry) -> Fragment:
    """Parse Codex ``token_count`` events."""
    calls: list[tuple[str, Call]] = []
    tools: list[Tooling] = []
    limits: tuple[Quota, ...] = ()
    limits_at = ""

    for record in records:
        payload = record.get("payload") or {}
        at = iso_epoch(record.get("timestamp")) or 0.0
        match record.get("type"):
            case "session_meta":
                # Ignore session_id here: a sub-agent's rollout file reports
                # its *parent's* thread id, which would corrupt attribution.
                # _carry_for already seeded carry.session from the filename.
                carry.project = pathlib.Path(payload.get("cwd") or carry.project).name
            case "turn_context":
                carry.model = payload.get("model") or carry.model
                carry.project = pathlib.Path(payload.get("cwd") or carry.project).name
            case "response_item":
                tools.extend(_codex_results(payload, at, carry))
            case "event_msg":
                if payload.get("type") == "user_message":
                    carry.prompt = payload.get("message") or carry.prompt
                elif payload.get("type") == "token_count":
                    stamp = record.get("timestamp") or ""
                    if (reported := payload.get("rate_limits")) and stamp > limits_at:
                        limits, limits_at = _codex_limits(reported), stamp
                    if entry := _codex_call(payload, at, stamp, carry):
                        calls.append(entry)
    return Fragment(calls=tuple(calls), tools=tuple(tools), limits=limits, limits_at=limits_at)


def _codex_results(payload: dict, at: float, carry: Carry) -> Iterator[Tooling]:
    """Parse tool calls and outputs from one ``response_item`` record."""
    kind = payload.get("type")
    if kind in ("custom_tool_call", "function_call"):
        carry.expect(payload.get("call_id"), payload.get("name") or "?")
    elif kind in ("custom_tool_call_output", "function_call_output"):
        name = carry.pending.pop(payload.get("call_id"), None)
        if name:
            yield Tooling(at, carry.session, name, len(json.dumps(payload.get("output") or "")))


def _codex_call(payload: dict, at: float, stamp: str, carry: Carry) -> tuple[str, Call] | None:
    """Parse the request described by a ``token_count`` event."""
    info = payload.get("info") or {}
    usage = info.get("last_token_usage")
    if not usage:
        return None
    if (total := info.get("total_token_usage")) is not None:
        if total == carry.total:
            return None  # A repeated event: the running total did not move.
        carry.total = total
    cached = usage.get("cached_input_tokens") or 0
    return (
        f"cx|{carry.session}|{stamp}|{usage.get('total_tokens')}",
        Call(
            at=at,
            source=Source.CODEX,
            session=carry.session,
            project=carry.project,
            model=carry.model,
            usage=Usage(
                input=max((usage.get("input_tokens") or 0) - cached, 0),
                cache_write=usage.get("cache_write_input_tokens") or 0,
                cache_read=cached,
                output=usage.get("output_tokens") or 0,
            ),
            thinking=usage.get("reasoning_output_tokens") or 0,
            prompt=carry.prompt,
        ),
    )


def _codex_limits(reported: dict) -> tuple[Quota, ...]:
    """Parse Codex quota windows and sort them by length.

    Name each by its length, not its key: "primary" has held the weekly window.
    """
    found = []
    for key in ("primary", "secondary"):
        limit = reported.get(key)
        if limit:
            minutes = limit.get("window_minutes") or 0
            window = Quota(
                name=seconds_span(minutes * 60),
                group="session" if minutes <= SESSION_MINUTES else "weekly",
                used_percent=float(limit.get("used_percent") or 0.0),
                resets_at=limit.get("resets_at"),
            )
            found.append((minutes, window))
    return tuple(window for _, window in sorted(found, key=lambda pair: pair[0]))


def _read_antigravity(records: Iterable[dict], carry: Carry) -> Fragment:
    """Parse Antigravity steps: user input, model calls, and tool results."""
    calls: list[tuple[str, Call]] = []
    tools: list[Tooling] = []

    for record in records:
        at = iso_epoch(record.get("created_at"))
        match record.get("type"):
            case "USER_INPUT":
                carry.prompt = _ag_prompt(record.get("content") or "") or carry.prompt
                # An interrupted turn can leave calls without results. Its
                # leftovers must not take the next turn's results.
                carry.queue.clear()
            case "PLANNER_RESPONSE":
                model = record.get("model")
                step = record.get("step_index")
                if record.get("status") != "DONE" or at is None or not model or step is None:
                    continue
                names = [
                    str(tc.get("name") or "?")
                    for tc in record.get("tool_calls") or ()
                    if isinstance(tc, dict)
                ]
                carry.queue.extend(names)
                tag = f"ag|{carry.session}|{step}"
                calls.append(
                    (
                        tag,
                        Call(
                            at=at,
                            source=Source.ANTIGRAVITY,
                            session=carry.session,
                            # The transcript records no working directory.
                            project="?",
                            model=model,
                            # input_tokens excludes cached tokens; nothing is
                            # reported as written to cache.
                            usage=Usage(
                                input=record.get("input_tokens") or 0,
                                cache_read=record.get("cache_read_tokens") or 0,
                                output=record.get("output_tokens") or 0,
                            ),
                            prompt=carry.prompt,
                            fanout=any(name in FANOUT_TOOLS for name in names),
                        ),
                    )
                )
            case "GENERIC":
                if carry.queue:
                    name = carry.queue.popleft()
                    size = len(record.get("content") or "")
                    tools.append(Tooling(at or 0.0, carry.session, name, size))
    return Fragment(calls=tuple(calls), tools=tuple(tools))


def _ag_prompt(content: str) -> str:
    """Return the user's text from an Antigravity input, without its wrapper."""
    opening, closing = "<USER_REQUEST>", "</USER_REQUEST>"
    if opening in content:
        return content.split(opening, 1)[1].split(closing, 1)[0].strip()
    return content.split("<ADDITIONAL_METADATA>", 1)[0].strip()


def _blocks(message: dict) -> Iterator[dict]:
    for block in message.get("content") or []:
        if isinstance(block, dict):
            yield block


def _transcripts(horizon: float) -> list[tuple[pathlib.Path, Source]]:
    """Return transcript files changed since ``horizon``."""
    found = []
    for root, source, pattern in TREES:
        for path in root.glob(pattern):
            try:
                if path.stat().st_mtime >= horizon:
                    found.append((path, source))
            except OSError:
                continue
    return found


def _rewritten(path: pathlib.Path, offset: int) -> bool:
    """Whether ``path`` has shrunk below ``offset`` (rewritten or rotated)."""
    try:
        return path.stat().st_size < offset
    except OSError:
        return False


def _tail(path: pathlib.Path, offset: int) -> tuple[list[str], int]:
    """Read complete lines after ``offset`` and return the new offset."""
    try:
        size = path.stat().st_size
    except OSError:
        return [], offset
    if size < offset:  # The file was rewritten or rotated.
        offset = 0
    if size == offset:
        return [], offset
    try:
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


def _decode(lines: Iterable[str]) -> Iterator[dict]:
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            yield record
