"""Antigravity: its transcripts, and its quota as its own CLI reports it.

``agy usage --json`` gives the quota windows and ``agy -p /credits`` the credit
balance. Neither spends tokens.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import time
import typing
from collections.abc import Iterable, Iterator

from ..model import FANOUT_TOOLS, Call, Credits, Quota, Reading, Source, Tooling, Usage
from ..text import iso_epoch
from .base import (
    MAX_PENDING,
    AgentStyle,
    Fragment,
    QuotaUnavailable,
    files_changed,
    group_rank,
    lines_records,
)

__all__ = ["AntigravityAccount", "AntigravityHarness"]

AG_ROOT = pathlib.Path.home() / ".gemini" / "antigravity-cli" / "brain"
# The full transcript, not transcript.jsonl: that one clips tool outputs near
# 4 KB, which would understate tool sizes.
TRANSCRIPTS = "*/.system_generated/logs/transcript_full.jsonl"

# A subagent's conversation opens with its task, as a message from its parent.
SENDER = re.compile(r"^\[Message\] timestamp=\S+ sender=([0-9a-f-]{36}) ", re.MULTILINE)

# Quota window keys, as (name, group).
WINDOWS = {"5h": ("5h", "session"), "weekly": ("week", "weekly")}
# Model groups, shortened to a scope. Unknown names are kept.
SCOPES = {"Gemini Models": "Gemini", "Claude and GPT models": "Claude/GPT"}
# Sorted first: the only scope the screen always shows.
AG_PRIMARY = "Gemini"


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
        return Carry(session=path.parents[2].name)

    def parse(self, lines: Iterable[str], carry: Carry) -> Fragment:
        calls: list[tuple[str, Call]] = []
        tools: list[Tooling] = []

        for record in lines_records(lines):
            at = iso_epoch(record.get("created_at"))
            match record.get("type"):
                case "SYSTEM_MESSAGE" if record.get("step_index") == 0:
                    if sender := SENDER.search(record.get("content") or ""):
                        carry.parent = sender[1]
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
                    call = Call(
                        at=at,
                        source=Source.ANTIGRAVITY,
                        session=carry.session,
                        project="?",  # The transcript records no working directory.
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
                        parent_session_id=carry.parent,
                    )
                    calls.append((f"ag|{carry.session}|{step}", call))
                case "GENERIC":
                    if carry.queue:
                        name = carry.queue.popleft()
                        size = len(record.get("content") or "")
                        tools.append(Tooling(at or 0.0, carry.session, name, size))
        return Fragment(calls=tuple(calls), tools=tuple(tools))


@dataclasses.dataclass(frozen=True, slots=True)
class AntigravityAccount:
    """The account behind ``agy``."""

    # Each ``agy`` command boots an embedded server for a second or two. The two
    # of one request run together and share this deadline.
    timeout: float = 10.0
    source: typing.ClassVar[Source] = Source.ANTIGRAVITY

    def fetch(self) -> Reading | None:
        """Run ``agy usage`` and ``agy /credits`` together.

        Without the usage answer there is no reading, so do not wait for the
        other command. Without the credits answer only the balance is unknown.
        """
        if shutil.which("agy") is None:
            return None
        deadline = time.monotonic() + self.timeout
        with (
            _started("agy", "usage", "--json") as usage,
            _started("agy", "-p", "/credits", "--output-format", "json") as credits,
        ):
            groups = _data(usage, deadline).get("groups")
            if not isinstance(groups, list):
                _kill(credits)
                raise QuotaUnavailable("agy usage gave no answer")
            remaining = _data(credits, deadline).get("remaining_credits")
        return Reading(
            at=time.time(),
            windows=_windows(groups),
            credits=Credits(int(remaining)) if _is_number(remaining) else None,
        )


# ------------------------------------------------------- internals: transcripts


@dataclasses.dataclass(slots=True)
class Carry:
    """What one transcript's next step may refer back to."""

    session: str = "?"
    parent: str | None = None
    prompt: str = ""
    # Tool names awaiting results. Results carry no call id; they follow their
    # request in order, one per call.
    queue: collections.deque[str] = dataclasses.field(
        default_factory=lambda: collections.deque(maxlen=MAX_PENDING)
    )


def _prompt(content: str) -> str:
    """Return the user's text from an Antigravity input, without its wrapper."""
    opening, closing = "<USER_REQUEST>", "</USER_REQUEST>"
    if opening in content:
        return content.split(opening, 1)[1].split(closing, 1)[0].strip()
    return content.split("<ADDITIONAL_METADATA>", 1)[0].strip()


# ------------------------------------------------------------- internals: quota


def _started(*command: str) -> subprocess.Popen[bytes]:
    """Start a command in a process group of its own, so that all of it can be killed."""
    try:
        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as error:
        raise QuotaUnavailable(str(error)) from error


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Kill a command not yet waited for, with every process it started."""
    with contextlib.suppress(OSError):  # It may have finished.
        os.killpg(process.pid, signal.SIGKILL)


def _data(process: subprocess.Popen[bytes], deadline: float) -> dict:
    """Return the data in a command's answer, or nothing. Kill it at ``deadline``."""
    try:
        output, _ = process.communicate(timeout=max(deadline - time.monotonic(), 0.0))
        answer = json.loads(output)
        data = answer["command"]["data"] if answer["status"] == "SUCCESS" else None
    except subprocess.TimeoutExpired:
        _kill(process)
        return {}
    except (ValueError, KeyError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def _windows(groups: list) -> tuple[Quota, ...]:
    """Convert Antigravity buckets to windows: the primary scope first, then by duration."""
    found = []
    for group in groups:
        if not isinstance(group, dict):
            continue
        model = group.get("name") or "?"
        for bucket in group.get("buckets") or ():
            if not isinstance(bucket, dict) or not _is_number(bucket.get("remaining_fraction")):
                continue
            key = bucket.get("window") or "?"
            name, kind = WINDOWS.get(key, (key, key))
            window = Quota(
                name=name,
                group=kind,
                used_percent=max(0.0, min(100.0, (1.0 - bucket["remaining_fraction"]) * 100.0)),
                resets_at=iso_epoch(bucket.get("reset_time")),
                scope=SCOPES.get(model, model),
            )
            found.append(window)
    return tuple(sorted(found, key=lambda q: (q.scope != AG_PRIMARY, group_rank(q.group))))


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)
