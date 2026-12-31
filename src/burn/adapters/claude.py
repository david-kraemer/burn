"""Claude Code: its transcripts, and its account's quota windows.

Claude Code does not write quota records to transcript files. Its ``/usage``
view gets quota data from an account endpoint. This module uses the same
endpoint and OAuth token. Claude Code stores the token in the macOS login
keychain, or in ``.credentials.json`` under its config directory. Read the
token for each request. Do not refresh or replace the token.
"""

from __future__ import annotations

import dataclasses
import functools
import http.client
import json
import os
import pathlib
import ssl
import subprocess
import sys
import time
import typing
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator

from ..background import Stop
from ..model import FANOUT_TOOLS, Call, Quota, Reading, Source, Spend, Tooling, Usage
from ..quota import CACHE_DIR, Response, group_rank, reading_cached, reading_polled
from ..text import id_short, iso_epoch
from .base import (
    AgentStyle,
    Fragment,
    call_merged,
    expect_result,
    files_changed,
    lines_records,
)

__all__ = []

CLAUDE_ROOT = pathlib.Path.home() / ".claude" / "projects"

# Claude Code writes each subagent's conversation to its own file under the
# parent session's directory (``<session>/subagents/[workflows/<id>/]agent-*``).
# Those records carry the parent's sessionId, so they join the parent's row.
# Skipping them misses roughly as much usage as the main transcripts hold.
SUBAGENTS = "*/*/subagents/**/*.jsonl"

USAGE_URL = "https://api.anthropic.com/api/oauth/usage"
KEYCHAIN_SERVICE = "Claude Code-credentials"
# Names a credentials file to use instead of Claude Code's own stores.
CREDENTIALS_VARIABLE = "BURN_CLAUDE_CREDENTIALS"
OAUTH_BETA = "oauth-2025-04-20"

CACHE = CACHE_DIR / "quota.json"
QUOTA_TIMEOUT = 4.0  # seconds, for the credentials lookup and the request together

NAMES = {"session": "5h", "weekly_all": "week", "weekly_scoped": "week"}


@dataclasses.dataclass(slots=True)
class Carry:
    """What one transcript's next record may refer back to."""

    prompt: str = ""
    pending: dict[str, str] = dataclasses.field(default_factory=dict)  # Tool names by call id.


@dataclasses.dataclass(frozen=True, slots=True)
class ClaudeHarness:
    """Claude Code's transcripts, subagents included."""

    root: pathlib.Path = CLAUDE_ROOT
    source: typing.ClassVar[Source] = Source.CLAUDE
    style: typing.ClassVar[AgentStyle] = AgentStyle("Claude", "cyan")

    def discover(self, horizon: float) -> Iterator[pathlib.Path]:
        return files_changed(self.root, ("*/*.jsonl", SUBAGENTS), horizon)

    def seed(self, path: pathlib.Path) -> Carry:
        return Carry()

    def parse(self, lines: Iterable[str], carry: Carry) -> Fragment:
        return _parsed(lines_records(lines), carry)


class ClaudeQuota:
    """The account endpoint behind Claude Code's ``/usage`` view."""

    source = Source.CLAUDE
    timeout = QUOTA_TIMEOUT

    def cached(self) -> Reading | None:
        return reading_cached(CACHE)

    def poll(self, stop: Stop | None = None) -> Reading | None:
        reported = functools.partial(_reported, self.timeout)
        return reading_polled(CACHE, self.timeout, reported, _reading, stop)


def claude_usage(usage: dict) -> Usage:
    """The token counts of one request, as its transcript reports them."""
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
            yield from lines_records(handle)
    except OSError:
        return


# ------------------------------------------------------- internals: transcripts


def _parsed(records: Iterable[dict], carry: Carry) -> Fragment:
    """Parse Claude assistant records and merge content blocks."""
    calls: dict[str, Call] = {}
    fanout: list[str] = []
    tools: list[Tooling] = []

    for record in records:
        kind = record.get("type")
        message = record.get("message") or {}
        if kind == "user":
            tools.extend(_results(record, message, carry))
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
            calls[tag] = call_merged(calls[tag], call) if tag in calls else call
        for block in _blocks(message):
            if block.get("type") == "tool_use":
                expect_result(carry.pending, block.get("id"), block.get("name"))
                if block.get("name") in FANOUT_TOOLS:
                    fanout.append(tag)
    return Fragment(calls=tuple(calls.items()), fanout=tuple(fanout), tools=tuple(tools))


def _results(record: dict, message: dict, carry: Carry) -> Iterator[Tooling]:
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


def _blocks(message: dict) -> Iterator[dict]:
    for block in message.get("content") or []:
        if isinstance(block, dict):
            yield block


# ------------------------------------------------------------- internals: quota


def _reading(now: float, payload: dict) -> Reading:
    return Reading(at=now, windows=_windows(payload), spend=_spend(payload))


def _reported(timeout: float) -> Response:
    """Request quota data once. Return an empty response on failure.

    The keychain read and the request share one deadline of ``timeout`` seconds.
    """
    deadline = time.monotonic() + timeout
    if (bearer := _token()) is None:
        return Response()
    request = urllib.request.Request(
        USAGE_URL,
        headers={"Authorization": f"Bearer {bearer}", "anthropic-beta": OAUTH_BETA},
    )
    if (left := deadline - time.monotonic()) <= 0.0:
        return Response()  # The keychain used the whole deadline.
    try:
        with urllib.request.urlopen(request, timeout=left, context=_trust()) as response:
            # The endpoint must report an object. Any other JSON value fails.
            return Response(payload=_answered(json.load(response)))
    except urllib.error.HTTPError as refused:
        # Several one-shot runs can exceed the endpoint limit. Respect the
        # requested wait time.
        return Response(retry_after=_patience(refused))
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ValueError, OSError):
        return Response()


def _answered(payload: object) -> dict | None:
    """Return the reported object. Return None for any other JSON value."""
    return payload if isinstance(payload, dict) else None


def _patience(refused: urllib.error.HTTPError) -> float:
    """Return the wait in seconds that a refusal asks for, or zero."""
    try:
        return max(float((refused.headers or {}).get("Retry-After") or 0.0), 0.0)
    except (TypeError, ValueError):
        return 0.0


def _token() -> str | None:
    """Return the first unexpired OAuth token. Return None if there is none."""
    return next(filter(None, map(_unexpired, _credentials())), None)


def _credentials() -> Iterator[str]:
    """Yield each stored credentials document, in lookup order.

    1. The file named by BURN_CLAUDE_CREDENTIALS. If it is set, look nowhere
       else: another store can hold another account, whose quota would be
       reported as the named one's.
    2. On macOS, the login keychain.
    3. ``.credentials.json`` in CLAUDE_CONFIG_DIR, or in ``~/.claude``.
       Claude Code uses it where there is no keychain.

    Each store is read only if the ones before it gave no unexpired token.
    """
    if named := os.environ.get(CREDENTIALS_VARIABLE):
        yield _file_credentials(pathlib.Path(named))
        return
    if sys.platform == "darwin":
        yield _keychain_credentials()
    home = pathlib.Path(os.environ.get("CLAUDE_CONFIG_DIR") or pathlib.Path.home() / ".claude")
    yield _file_credentials(home / ".credentials.json")


def _file_credentials(path: pathlib.Path) -> str:
    """Return a credentials file's text, or nothing if it cannot be read.

    ``~`` stands for the home directory. An unknown ``~user`` is a RuntimeError.
    """
    try:
        return path.expanduser().read_text(encoding="utf-8")
    except (OSError, ValueError, RuntimeError):
        return ""


def _keychain_credentials() -> str:
    """Return the keychain item's text, or nothing if it cannot be read."""
    try:
        found = subprocess.run(
            ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"],
            capture_output=True,
            text=True,
            timeout=QUOTA_TIMEOUT,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return found.stdout


def _unexpired(document: str) -> str | None:
    """Return a credentials document's token. Return None if it is invalid or expired."""
    try:
        credentials = json.loads(document)["claudeAiOauth"]
        token = credentials.get("accessToken")
        # Python's JSON accepts NaN, which is never later than now.
        current = credentials.get("expiresAt", 0) / 1000 > time.time()
    except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
        return None
    # Claude Code replaces expired tokens in its own store. Do not write tokens
    # from burn.
    return token if current and isinstance(token, str) and token else None


def _trust() -> ssl.SSLContext | None:
    """Return a TLS context that verifies certificates.

    Use certifi if it is available. Otherwise, use the system trust store.
    """
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


def _windows(payload: dict) -> tuple[Quota, ...]:
    """Convert reported limits to windows. Sort them by duration."""
    found = [_quota(entry) for entry in payload.get("limits", ()) if isinstance(entry, dict)]
    return tuple(sorted(found, key=lambda q: (group_rank(q.group), q.name)))


def _quota(entry: dict) -> Quota:
    """Convert one reported limit to a quota window."""
    kind = str(entry.get("kind") or "?")
    model = ((entry.get("scope") or {}).get("model") or {}).get("display_name")
    return Quota(
        name=NAMES.get(kind, kind),
        group=str(entry.get("group") or kind.split("_")[0]),
        used_percent=float(entry.get("percent") or 0.0),
        resets_at=iso_epoch(entry.get("resets_at")),
        scope=model,
        active=bool(entry.get("is_active")),
    )


def _spend(payload: dict) -> Spend | None:
    """Return extra-usage credits if they are enabled and valid."""
    block = payload.get("spend")
    if not isinstance(block, dict) or not block.get("enabled"):
        return None
    try:
        return Spend(used=_money(block["used"]), cap=_money(block["limit"]))
    except (KeyError, TypeError, ValueError):
        return None


def _money(amount: dict) -> float:
    """Convert a minor currency value to a major currency value."""
    return amount["amount_minor"] / 10 ** amount.get("exponent", 2)
