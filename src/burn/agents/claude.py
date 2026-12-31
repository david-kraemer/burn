"""Claude Code: its transcripts, and its account's quota windows.

Claude Code does not write quota records to transcript files. Its ``/usage``
view gets quota data from an account endpoint. This module uses the same
endpoint and OAuth token. Claude Code stores the token in the macOS login
keychain, or in ``.credentials.json`` under its config directory. Read the
token for each request. Do not refresh or replace the token.
"""

from __future__ import annotations

import contextlib
import dataclasses
import http.client
import json
import os
import pathlib
import ssl
import subprocess
import sys
import threading
import time
import typing
import urllib.error
import urllib.request
from collections.abc import Iterable, Iterator

import certifi

from ..background import (
    Cancelled,
    child_process,
    future_result,
    process_output,
    run_detached,
)
from ..model import FANOUT_TOOLS, Call, Quota, Reading, Source, Spend, Tooling, Usage
from ..text import id_short, iso_epoch
from .base import (
    AgentStyle,
    Fragment,
    QuotaUnavailable,
    call_merged,
    expect_result,
    files_changed,
    group_rank,
    lines_records,
)

__all__ = ["ClaudeAccount", "ClaudeHarness"]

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

NAMES = {"session": "5h", "weekly_all": "week", "weekly_scoped": "week"}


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
        calls: dict[str, Call] = {}
        fanout: list[str] = []
        tools: list[Tooling] = []

        for record in lines_records(lines):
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


@dataclasses.dataclass(frozen=True, slots=True)
class ClaudeAccount:
    """The account endpoint behind Claude Code's ``/usage`` view."""

    timeout: float = 4.0  # For the credentials lookup and the request together.
    source: typing.ClassVar[Source] = Source.CLAUDE

    def fetch(self, cancel: threading.Event) -> Reading:
        if cancel.is_set():
            raise Cancelled
        deadline = time.monotonic() + self.timeout
        documents = _credentials_documents(deadline, cancel)
        token = next(filter(None, map(_unexpired_token, documents)), None)
        if token is None:
            raise QuotaUnavailable("no unexpired token")
        left = deadline - time.monotonic()
        if cancel.is_set():
            raise Cancelled
        if left <= 0:
            raise QuotaUnavailable("the credentials lookup used all the time")

        request = urllib.request.Request(
            USAGE_URL, headers={"Authorization": f"Bearer {token}", "anthropic-beta": OAUTH_BETA}
        )
        trusted = ssl.create_default_context(cafile=certifi.where())

        def answer() -> object:
            try:
                with urllib.request.urlopen(request, timeout=left, context=trusted) as response:
                    return json.load(response)
            except urllib.error.HTTPError as refused:
                refused.close()  # It is a response too, with a connection of its own.
                raise

        try:
            # On a thread of its own: nothing can interrupt a blocked request,
            # but a cancelled one can be left behind.
            report = future_result(run_detached(answer), deadline, cancel)
        except urllib.error.HTTPError as refused:
            raise QuotaUnavailable(str(refused), _retry_after(refused)) from refused
        except (OSError, http.client.HTTPException, ValueError) as error:
            raise QuotaUnavailable(str(error)) from error
        try:
            return Reading(at=time.time(), windows=_windows(report), spend=_spend(report))
        except (AttributeError, TypeError, ValueError) as error:
            raise QuotaUnavailable("the answer makes no sense") from error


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


@dataclasses.dataclass(slots=True)
class Carry:
    """What one transcript's next record may refer back to."""

    prompt: str = ""
    pending: dict[str, str] = dataclasses.field(default_factory=dict)  # Tool names by call id.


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


def _credentials_documents(deadline: float, cancel: threading.Event) -> Iterator[str]:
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
        yield _file_text(pathlib.Path(named))
        return
    if sys.platform == "darwin":
        lookup = ["security", "find-generic-password", "-s", KEYCHAIN_SERVICE, "-w"]
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            with child_process(lookup) as process:
                document = process_output(process, deadline, cancel).decode(errors="replace")
            yield document
    home = pathlib.Path(os.environ.get("CLAUDE_CONFIG_DIR") or pathlib.Path.home() / ".claude")
    yield _file_text(home / ".credentials.json")


def _file_text(path: pathlib.Path) -> str:
    """Return a file's text, or nothing if it cannot be read.

    ``~`` stands for the home directory. An unknown ``~user`` is a RuntimeError.
    """
    try:
        return path.expanduser().read_text(encoding="utf-8")
    except (OSError, ValueError, RuntimeError):
        return ""


def _unexpired_token(document: str) -> str | None:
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


def _retry_after(refused: urllib.error.HTTPError) -> float:
    """Return the wait in seconds that a refusal asks for, or zero."""
    try:
        return max(float((refused.headers or {}).get("Retry-After") or 0.0), 0.0)
    except (TypeError, ValueError):
        return 0.0


def _windows(report: dict) -> tuple[Quota, ...]:
    """Convert reported limits to windows. Sort them by duration."""
    found = []
    for limit in report.get("limits") or ():
        if not isinstance(limit, dict):
            continue
        kind = str(limit.get("kind") or "?")
        window = Quota(
            name=NAMES.get(kind, kind),
            group=str(limit.get("group") or kind.split("_")[0]),
            used_percent=float(limit.get("percent") or 0.0),
            resets_at=iso_epoch(limit.get("resets_at")),
            scope=((limit.get("scope") or {}).get("model") or {}).get("display_name"),
            active=bool(limit.get("is_active")),
        )
        found.append(window)
    return tuple(sorted(found, key=lambda window: (group_rank(window.group), window.name)))


def _spend(report: dict) -> Spend | None:
    """Return extra-usage credits if they are enabled and valid."""
    spend = report.get("spend")
    if not isinstance(spend, dict) or not spend.get("enabled"):
        return None
    try:
        # Amounts come in minor units, such as cents.
        used, cap = (
            amount["amount_minor"] / 10 ** amount.get("exponent", 2)
            for amount in (spend["used"], spend["limit"])
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return Spend(used=used, cap=cap)
