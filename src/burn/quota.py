"""Read account quota windows for Claude and Antigravity.

Claude Code does not write quota records to transcript files. Its ``/usage``
view gets quota data from an account endpoint. This module uses the same
endpoint and OAuth token. Claude Code stores the token in the macOS login
keychain, or in ``.credentials.json`` under its config directory. Read the
token for each request. Do not refresh or replace the token.

Antigravity reports its quota through its own CLI: ``agy usage --json`` and
``agy -p /credits --output-format json``. Neither spends tokens.

Both report percentages. Neither reports a token allowance. Each source has
its own cache, claim and backoff; the engine that manages them is shared.
"""

from __future__ import annotations

import contextlib
import dataclasses
import http.client
import json
import os
import pathlib
import shutil
import signal
import ssl
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator

from .format import iso_epoch
from .model import Credits, Quota, Reading, Spend

__all__ = []

USAGE_URL = "https://api.anthropic.com/api/oauth/usage"
KEYCHAIN_SERVICE = "Claude Code-credentials"
# Names a credentials file to use instead of Claude Code's own stores.
CREDENTIALS_VARIABLE = "BURN_CLAUDE_CREDENTIALS"
OAUTH_BETA = "oauth-2025-04-20"

QUOTA_TIMEOUT = 4.0  # seconds; the live dashboard must not wait for the network

# Each ``agy`` invocation boots an embedded server for a second or two. The two
# invocations of one poll run together and share this deadline.
AG_QUOTA_TIMEOUT = 10.0
# How long to wait for a killed ``agy`` to release its output pipe.
REAP_TIMEOUT = 1.0

# Each ``burn --once`` starts a new process. An in-process interval would not
# limit requests across processes. The cache shares the interval and provides
# the window shape for the first frame.
CACHE = pathlib.Path.home() / ".cache" / "burn" / "quota.json"
AG_CACHE = CACHE.with_name("quota-ag.json")

# Request interval. The cache carries it across processes. The lease stops
# instances on the same interval from requesting together.
QUOTA_TTL = 120.0
# Data older than this interval keeps its window shape. It does not keep its values.
QUOTA_STALE = 900.0
# Maximum delay after a failed request. Delays double from QUOTA_TTL up to it.
MAX_BACKOFF = 900.0

# Window names in shortest-first order. Put unknown names last.
ORDER = ("session", "weekly", "monthly")

NAMES = {"session": "5h", "weekly_all": "week", "weekly_scoped": "week"}

# Antigravity window keys, as (name, group).
AG_WINDOWS = {"5h": ("5h", "session"), "weekly": ("week", "weekly")}
# Antigravity group names, shortened to a scope. Unknown names are kept.
AG_SCOPES = {"Gemini Models": "Gemini", "Claude and GPT models": "Claude/GPT"}
# Drawn first: the only scope the TUI always shows.
AG_PRIMARY = "Gemini"


def quota_reading() -> Reading | None:
    """Return cached or reported Claude quota data.

    Return the last window shape if a request fails. Mark its values as
    pending if the data is stale.
    """
    return _polled(CACHE, QUOTA_TIMEOUT, _reported, _claude_reading)


def quota_shape() -> Reading | None:
    """Return the cached Claude window shape without a network request."""
    return _usable(_cached(CACHE)[0])


def ag_reading() -> Reading | None:
    """Return cached or reported Antigravity quota data.

    Without ``agy`` on the PATH there is nothing to ask. That is not a failed
    request: it sets no backoff.
    """
    if shutil.which("agy") is None:
        return None
    return _polled(AG_CACHE, AG_QUOTA_TIMEOUT, _ag_reported, _ag_reading)


def ag_shape() -> Reading | None:
    """Return the cached Antigravity window shape without running ``agy``."""
    return _usable(_cached(AG_CACHE)[0])


@dataclasses.dataclass(frozen=True, slots=True)
class Response:
    """Result from one quota request.

    No payload means the request failed. ``retry_after`` is the wait the
    server asked for, if any.
    """

    payload: dict | None = None
    retry_after: float = 0.0


# -------------------------------------------------------------------- internals


def _polled(
    cache: pathlib.Path,
    timeout: float,
    reported: Callable[[], Response],
    taken: Callable[[float, dict], Reading],
) -> Reading | None:
    """Return cached data, or request new data if it is due and unclaimed.

    ``reported`` makes one request. ``taken`` converts its payload to a
    reading. The cache at ``cache`` carries the interval, the claim and the
    backoff across processes.
    """
    stored, blocked, _ = _cached(cache)
    now = time.time()
    # Draw current data and blocked data as they stand. TTL is shorter than
    # STALE. Current data is never marked pending.
    if not _due(stored, blocked, now) or not _leased(cache, timeout):
        return _usable(stored)
    try:
        # Another process can save between the check and the claim. Read the
        # record again under the claim, so its backoff is the shared one.
        stored, blocked, backoff = _cached(cache)
        if not _due(stored, blocked, now):
            return _usable(stored)
        # Save before the claim drops, so the next claimant reads this answer.
        return _recorded(cache, reported(), taken, stored, backoff, now)
    finally:
        _release(cache)


def _due(stored: Reading | None, blocked: float, now: float) -> bool:
    """Return true if the data expired and the rate-limit delay ended."""
    return now >= blocked and (stored is None or now - stored.at >= QUOTA_TTL)


def _usable(stored: Reading | None) -> Reading | None:
    """Return current values, or the window shape if values are stale."""
    if stored is None:
        return None
    if time.time() - stored.at < QUOTA_STALE:
        return stored
    return dataclasses.replace(stored, pending=True)


def _recorded(
    cache: pathlib.Path,
    answer: Response,
    taken: Callable[[float, dict], Reading],
    stored: Reading | None,
    backoff: float,
    now: float,
) -> Reading | None:
    """Save one response and return the data to draw.

    A failure of any kind delays the next request from every process. A
    success clears the delay.
    """
    if answer.payload is None:
        delay = _backoff(backoff, answer.retry_after)
        _save(cache, stored, retry_at=now + delay, backoff=delay)
        return _usable(stored)
    reading = taken(now, answer.payload)
    _save(cache, reading)
    return reading


def _claude_reading(now: float, payload: dict) -> Reading:
    return Reading(at=now, windows=_windows(payload), spend=_spend(payload))


def _backoff(last: float, asked: float) -> float:
    """Return the delay after a failure: double the last delay, at least QUOTA_TTL.

    A longer wait asked for by the server wins. MAX_BACKOFF caps both.
    """
    return min(max(asked, 2 * last, QUOTA_TTL), MAX_BACKOFF)


def _reported() -> Response:
    """Request quota data once. Return an empty response on failure.

    The keychain read and the request share one deadline. Quitting cannot
    cancel this work. The terminal waits for TIMEOUT, not for both timeouts.
    """
    deadline = time.monotonic() + QUOTA_TIMEOUT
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
    rank = {name: index for index, name in enumerate(ORDER)}
    return tuple(sorted(found, key=lambda q: (rank.get(q.group, len(ORDER)), q.name)))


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


def _ag_reported() -> Response:
    """Run ``agy usage`` and ``agy /credits`` together under one deadline.

    The usage answer decides success. A failed credits answer only leaves the
    credits unknown; it does not discard valid windows. A failed usage answer
    kills the credits command at once rather than wait for an unused result.
    """
    deadline = time.monotonic() + AG_QUOTA_TIMEOUT
    usage = _spawned(["agy", "usage", "--json"])
    credits = _spawned(["agy", "-p", "/credits", "--output-format", "json"])
    usage_data = _ag_data(_finished(usage, deadline), "usage")
    if usage_data is None or _ag_windows(usage_data) is None:
        if credits is not None:
            _kill(credits)
        return Response()
    credits_data = _ag_data(_finished(credits, deadline), "credits")
    return Response(payload={"usage": usage_data, "credits": credits_data})


def _ag_reading(now: float, payload: dict) -> Reading:
    return Reading(
        at=now,
        windows=_ag_windows(payload.get("usage") or {}) or (),
        credits=_ag_credits(payload.get("credits")),
    )


def _spawned(command: list[str]) -> subprocess.Popen[bytes] | None:
    """Start one ``agy`` command in its own process group. Return None if it cannot start.

    The group lets a late command be killed with every process it started.
    """
    try:
        return subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError:
        return None


def _finished(process: subprocess.Popen[bytes] | None, deadline: float) -> object:
    """Wait for a started command until ``deadline``. Return its parsed JSON, or None.

    Kill a command that misses the deadline, with its group: a child that
    still holds the output pipe would otherwise keep the wait going.
    """
    if process is None:
        return None
    try:
        out, _ = process.communicate(timeout=max(deadline - time.monotonic(), 0.0))
    except subprocess.TimeoutExpired:
        _kill(process)
        return None
    if process.returncode != 0:
        return None
    try:
        return json.loads(out)
    except ValueError:
        return None


def _kill(process: subprocess.Popen[bytes]) -> None:
    """Kill a started command with its process group, and reap it."""
    with contextlib.suppress(OSError):
        os.killpg(process.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        process.communicate(timeout=REAP_TIMEOUT)


def _ag_data(answer: object, command: str) -> dict | None:
    """Return the ``data`` object of a successful ``agy`` answer to ``command``."""
    if not isinstance(answer, dict) or answer.get("status") != "SUCCESS":
        return None
    block = answer.get("command")
    if not isinstance(block, dict) or block.get("name", command) != command:
        return None
    data = block.get("data")
    return data if isinstance(data, dict) else None


def _ag_windows(data: dict) -> tuple[Quota, ...] | None:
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
        and (window := _ag_quota(bucket, str(group.get("name") or "?"))) is not None
    ]
    rank = {name: index for index, name in enumerate(ORDER)}
    return tuple(
        sorted(found, key=lambda q: (q.scope != AG_PRIMARY, rank.get(q.group, len(ORDER))))
    )


def _ag_quota(bucket: dict, group: str) -> Quota | None:
    """Convert one bucket. Return None if it reports no remaining fraction."""
    remaining = bucket.get("remaining_fraction")
    if isinstance(remaining, bool) or not isinstance(remaining, int | float):
        return None
    window = str(bucket.get("window") or "?")
    name, kind = AG_WINDOWS.get(window, (window, window))
    return Quota(
        name=name,
        group=kind,
        used_percent=max(0.0, min(100.0, (1.0 - remaining) * 100.0)),
        resets_at=iso_epoch(bucket.get("reset_time")),
        scope=AG_SCOPES.get(group, group),
    )


def _ag_credits(data: object) -> Credits | None:
    """Return the AI-credit balance, or None if it is missing or not a number."""
    if not isinstance(data, dict):
        return None
    remaining = data.get("remaining_credits")
    if isinstance(remaining, bool) or not isinstance(remaining, int | float):
        return None
    return Credits(remaining=int(remaining))


def _cached(cache: pathlib.Path) -> tuple[Reading | None, float, float]:
    """Return the last saved reading, the next request time, and the last delay."""
    try:
        stored = json.loads(cache.read_text())
    except (OSError, ValueError):
        return None, 0.0, 0.0  # Request new data for missing or invalid data.
    if not isinstance(stored, dict):
        return None, 0.0, 0.0
    try:
        blocked = float(stored.get("retry_at") or 0.0)
        backoff = float(stored.get("backoff") or 0.0)
    except (TypeError, ValueError):
        blocked = backoff = 0.0
    if not stored.get("at"):
        return None, blocked, backoff  # A request failed before the first reading.
    try:
        return (
            Reading(
                at=float(stored["at"]),
                windows=tuple(Quota(**window) for window in stored["windows"]),
                spend=Spend(**stored["spend"]) if stored.get("spend") else None,
                credits=Credits(**stored["credits"]) if stored.get("credits") else None,
            ),
            blocked,
            backoff,
        )
    except (ValueError, TypeError, KeyError):
        return None, blocked, backoff


def _leased(cache: pathlib.Path, timeout: float) -> bool:
    """Claim the right to make the next request.

    Instances started together can read the cache at the same moment. They
    can then all request data at every interval. Only one process can create
    the claim. A claim lasts longer than a request. A claim from a dead
    process expires.
    """
    lease = cache.with_suffix(".lease")
    try:
        lease.parent.mkdir(parents=True, exist_ok=True)
        if time.time() - lease.stat().st_mtime < timeout * 2:
            return False  # Another instance is part-way through a request.
        lease.unlink(missing_ok=True)  # A process died while holding the claim.
    except OSError:
        pass  # No claim exists, or the claim cannot be read.
    try:
        os.close(os.open(lease, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        return False  # Another instance created the claim first.
    except OSError:
        return True  # The claim is optional. Do not block the request.
    return True


def _release(cache: pathlib.Path) -> None:
    """Remove the request claim."""
    with contextlib.suppress(OSError):
        cache.with_suffix(".lease").unlink(missing_ok=True)


def _save(
    cache: pathlib.Path, taken: Reading | None, retry_at: float = 0.0, backoff: float = 0.0
) -> None:
    """Save a reading with a temporary file."""
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        scratch = cache.with_suffix(f".{os.getpid()}.tmp")
        scratch.write_text(json.dumps(_record(taken, retry_at, backoff)))
        scratch.replace(cache)
    except OSError:
        pass  # The cache is optional.


def _record(taken: Reading | None, retry_at: float = 0.0, backoff: float = 0.0) -> dict:
    """Convert a reading to JSON-compatible values.

    ``retry_at`` is when any process may request next; ``backoff`` is the
    delay that set it, which the next failure doubles.
    """
    if taken is None:
        return {
            "at": None,
            "windows": [],
            "spend": None,
            "credits": None,
            "retry_at": retry_at,
            "backoff": backoff,
        }
    return {
        "at": taken.at,
        "windows": [dataclasses.asdict(window) for window in taken.windows],
        "spend": dataclasses.asdict(taken.spend) if taken.spend is not None else None,
        "credits": dataclasses.asdict(taken.credits) if taken.credits is not None else None,
        "retry_at": retry_at,
        "backoff": backoff,
    }
