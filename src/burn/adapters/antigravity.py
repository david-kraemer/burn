"""Antigravity: its transcripts, and its quota as its own CLI reports it.

``agy usage --json`` gives the quota windows and ``agy -p /credits`` the credit
balance. Neither spends tokens.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import json
import pathlib
import shutil
import subprocess
import time
import typing
from collections.abc import Iterable, Iterator

from ..background import Stop
from ..model import FANOUT_TOOLS, Call, Credits, Quota, Reading, Source, Tooling, Usage
from ..quota import CACHE_DIR, Response, group_rank, reading_cached, reading_polled
from ..text import id_short, iso_epoch
from .base import MAX_PENDING, AgentStyle, Fragment, files_changed, lines_records

__all__ = []

AG_ROOT = pathlib.Path.home() / ".gemini" / "antigravity-cli" / "brain"
# The full transcript, not transcript.jsonl: that one clips tool outputs near
# 4 KB, which would understate tool sizes.
TRANSCRIPTS = "*/.system_generated/logs/transcript_full.jsonl"

AG_CACHE = CACHE_DIR / "quota-ag.json"
# Each ``agy`` invocation boots an embedded server for a second or two. The two
# invocations of one poll run together and share this deadline.
AG_QUOTA_TIMEOUT = 10.0

# Quota window keys, as (name, group).
WINDOWS = {"5h": ("5h", "session"), "weekly": ("week", "weekly")}
# Model groups, shortened to a scope. Unknown names are kept.
SCOPES = {"Gemini Models": "Gemini", "Claude and GPT models": "Claude/GPT"}
# Sorted first: the only scope the screen always shows.
AG_PRIMARY = "Gemini"


def _queue() -> collections.deque[str]:
    return collections.deque(maxlen=MAX_PENDING)


@dataclasses.dataclass(slots=True)
class Carry:
    """What one transcript's next step may refer back to."""

    session: str = "?"
    prompt: str = ""
    # Tool names awaiting results. Results carry no call id; they follow their
    # request in order, one per call.
    queue: collections.deque[str] = dataclasses.field(default_factory=_queue)


@dataclasses.dataclass(frozen=True, slots=True)
class AntigravityHarness:
    """Antigravity's conversations."""

    root: pathlib.Path = AG_ROOT
    source: typing.ClassVar[Source] = Source.ANTIGRAVITY
    style: typing.ClassVar[AgentStyle] = AgentStyle(
        "Gemini", "bright_blue", primary=AG_PRIMARY, unread="no quota data", optional=True
    )

    def discover(self, horizon: float) -> Iterator[pathlib.Path]:
        return files_changed(self.root, (TRANSCRIPTS,), horizon)

    def seed(self, path: pathlib.Path) -> Carry:
        # brain/<conversation>/.system_generated/logs/transcript_full.jsonl
        return Carry(session=id_short(path.parents[2].name))

    def parse(self, lines: Iterable[str], carry: Carry) -> Fragment:
        return _parsed(lines_records(lines), carry)


class AntigravityQuota:
    """The account behind ``agy``."""

    source = Source.ANTIGRAVITY
    timeout = AG_QUOTA_TIMEOUT

    def cached(self) -> Reading | None:
        return reading_cached(AG_CACHE)

    def poll(self, stop: Stop | None = None) -> Reading | None:
        """Without ``agy`` on the PATH there is nothing to ask. That is not a
        failed request: it sets no backoff."""
        if shutil.which("agy") is None:
            return None
        stop = stop or Stop()
        reported = functools.partial(_reported, self.timeout, stop)
        return reading_polled(AG_CACHE, self.timeout, reported, _reading, stop)


# ------------------------------------------------------- internals: transcripts


def _parsed(records: Iterable[dict], carry: Carry) -> Fragment:
    """Parse transcript steps: user input, model calls, and tool results."""
    calls: list[tuple[str, Call]] = []
    tools: list[Tooling] = []

    for record in records:
        at = iso_epoch(record.get("created_at"))
        match record.get("type"):
            case "USER_INPUT":
                carry.prompt = _prompt(record.get("content") or "") or carry.prompt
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


def _prompt(content: str) -> str:
    """Return the user's text from an Antigravity input, without its wrapper."""
    opening, closing = "<USER_REQUEST>", "</USER_REQUEST>"
    if opening in content:
        return content.split(opening, 1)[1].split(closing, 1)[0].strip()
    return content.split("<ADDITIONAL_METADATA>", 1)[0].strip()


# ------------------------------------------------------------- internals: quota


def _reading(now: float, payload: dict) -> Reading:
    return Reading(
        at=now,
        windows=_windows(payload.get("usage") or {}) or (),
        credits=_credits(payload.get("credits")),
    )


def _reported(timeout: float, stop: Stop) -> Response:
    """Run ``agy usage`` and ``agy /credits`` together under one deadline.

    The usage answer decides success. A failed credits answer only leaves the
    credits unknown; it does not discard valid windows. After a failed usage
    answer, leaving the block kills the credits command rather than wait for
    an unused result.
    """
    deadline = time.monotonic() + timeout
    with (
        stop.child(["agy", "usage", "--json"]) as usage,
        stop.child(["agy", "-p", "/credits", "--output-format", "json"]) as credits,
    ):
        usage_data = _data(_answer(usage, deadline), "usage")
        if usage_data is None or _windows(usage_data) is None:
            return Response()
        credits_data = _data(_answer(credits, deadline), "credits")
    if stop.is_set():
        return Response()  # Killed part-way: do not save the balance as unknown.
    return Response(payload={"usage": usage_data, "credits": credits_data})


def _answer(process: subprocess.Popen[bytes] | None, deadline: float) -> object:
    """A started command's parsed JSON, or None if it fails or misses the deadline."""
    if process is None:
        return None
    try:
        out, _ = process.communicate(timeout=max(deadline - time.monotonic(), 0.0))
    except subprocess.TimeoutExpired:
        return None
    if process.returncode != 0:
        return None
    with contextlib.suppress(ValueError):
        return json.loads(out)
    return None


def _data(answer: object, command: str) -> dict | None:
    """Return the ``data`` object of a successful ``agy`` answer to ``command``."""
    if not isinstance(answer, dict) or answer.get("status") != "SUCCESS":
        return None
    block = answer.get("command")
    if not isinstance(block, dict) or block.get("name", command) != command:
        return None
    data = block.get("data")
    return data if isinstance(data, dict) else None


def _windows(data: dict) -> tuple[Quota, ...] | None:
    """Convert Antigravity buckets to windows. Return None if there are no groups.

    Keep every bucket. Sort the primary scope first, then by duration.
    """
    groups = data.get("groups")
    if not isinstance(groups, list):
        return None
    found = [
        window
        for group in groups
        if isinstance(group, dict)
        for bucket in group.get("buckets") or ()
        if isinstance(bucket, dict)
        and (window := _quota(bucket, str(group.get("name") or "?"))) is not None
    ]
    return tuple(sorted(found, key=lambda q: (q.scope != AG_PRIMARY, group_rank(q.group))))


def _quota(bucket: dict, group: str) -> Quota | None:
    """Convert one bucket. Return None if it reports no remaining fraction."""
    remaining = bucket.get("remaining_fraction")
    if isinstance(remaining, bool) or not isinstance(remaining, int | float):
        return None
    window = str(bucket.get("window") or "?")
    name, kind = WINDOWS.get(window, (window, window))
    return Quota(
        name=name,
        group=kind,
        used_percent=max(0.0, min(100.0, (1.0 - remaining) * 100.0)),
        resets_at=iso_epoch(bucket.get("reset_time")),
        scope=SCOPES.get(group, group),
    )


def _credits(data: object) -> Credits | None:
    """Return the AI-credit balance, or None if it is missing or not a number."""
    if not isinstance(data, dict):
        return None
    remaining = data.get("remaining_credits")
    if isinstance(remaining, bool) or not isinstance(remaining, int | float):
        return None
    return Credits(remaining=int(remaining))
