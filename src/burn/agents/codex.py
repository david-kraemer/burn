"""Codex: its rollout files, which hold its quota windows as well."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import typing
from collections.abc import Iterable, Iterator

from ..model import Call, Quota, Source, Tooling, Usage
from ..text import iso_epoch, seconds_span
from .base import AgentStyle, Fragment, expect_result, files_changed, lines_records

__all__ = ["CodexHarness"]

CODEX_ROOT = pathlib.Path.home() / ".codex" / "sessions"

# Windows up to this length are short-term limits; longer ones are weekly.
SESSION_MINUTES = 360


@dataclasses.dataclass(frozen=True, slots=True)
class CodexHarness:
    """Codex's rollout files."""

    root: pathlib.Path = CODEX_ROOT
    source: typing.ClassVar[Source] = Source.CODEX
    style: typing.ClassVar[AgentStyle] = AgentStyle(
        "Codex", "magenta", unread="no rate-limit event seen"
    )

    def discover(self, horizon: float) -> Iterator[pathlib.Path]:
        return files_changed(self.root, ("*/*/*/rollout-*.jsonl",), horizon)

    def seed(self, path: pathlib.Path) -> Carry:
        return Carry(session=path.stem[-36:])

    def parse(self, lines: Iterable[str], carry: Carry) -> Fragment:
        calls: list[tuple[str, Call]] = []
        tools: list[Tooling] = []
        limits: tuple[Quota, ...] = ()
        limits_at = 0.0

        for record in lines_records(lines):
            payload = record.get("payload") or {}
            at = iso_epoch(record.get("timestamp")) or 0.0
            match record.get("type"):
                case "session_meta":
                    # Ignore session_id here: a sub-agent's rollout file reports
                    # its *parent's* thread id, which would corrupt attribution.
                    # seed() took carry.session from the filename. A forked rollout
                    # repeats its parent's record too, so check whose this one is.
                    if payload.get("id") == carry.session:
                        carry.parent = payload.get("parent_thread_id")
                    carry.project = pathlib.Path(payload.get("cwd") or carry.project).name
                case "turn_context":
                    carry.model = payload.get("model") or carry.model
                    carry.project = pathlib.Path(payload.get("cwd") or carry.project).name
                case "response_item":
                    tools.extend(_results(payload, at, carry))
                case "event_msg":
                    if payload.get("type") == "user_message":
                        carry.prompt = payload.get("message") or carry.prompt
                    elif payload.get("type") == "token_count":
                        stamp = record.get("timestamp") or ""
                        # An event may name no window. It says nothing new, so it
                        # must not replace one that does.
                        if at > limits_at and (found := _limits(payload.get("rate_limits") or {})):
                            limits, limits_at = found, at
                        if entry := _call(payload, at, stamp, carry):
                            calls.append(entry)
        return Fragment(calls=tuple(calls), tools=tuple(tools), limits=limits, limits_at=limits_at)


# -------------------------------------------------------------------- internals


@dataclasses.dataclass(slots=True)
class Carry:
    """What one rollout's next record may refer back to."""

    session: str = "?"
    parent: str | None = None
    project: str = "?"
    model: str = "?"
    prompt: str = ""
    pending: dict[str, str] = dataclasses.field(default_factory=dict)  # Tool names by call id.
    # The running total at the last token_count event. Codex repeats the event
    # with an unchanged total; only a change is a new request.
    total: dict | None = None


def _results(payload: dict, at: float, carry: Carry) -> Iterator[Tooling]:
    """Parse tool calls and outputs from one ``response_item`` record."""
    kind = payload.get("type")
    if kind in ("custom_tool_call", "function_call"):
        expect_result(carry.pending, payload.get("call_id"), payload.get("name") or "?")
    elif kind in ("custom_tool_call_output", "function_call_output"):
        name = carry.pending.pop(payload.get("call_id"), None)
        if name:
            yield Tooling(at, carry.session, name, len(json.dumps(payload.get("output") or "")))


def _call(payload: dict, at: float, stamp: str, carry: Carry) -> tuple[str, Call] | None:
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
            parent_session_id=carry.parent,
        ),
    )


def _limits(reported: dict) -> tuple[Quota, ...]:
    """Parse quota windows and sort them by length.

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
