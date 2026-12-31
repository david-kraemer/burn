"""Quota data: each account's answers, the cache they share, and the background polls."""

import contextlib
import dataclasses
import io
import json
import os
import subprocess
import sys
import threading
import time
import urllib.error

import pytest

from burn import quota
from burn.adapters import antigravity, claude
from burn.adapters.antigravity import AntigravityQuota
from burn.adapters.claude import ClaudeQuota
from burn.background import Stop
from burn.model import Quota, Reading, Source, Spend
from burn.quota import QuotaService
from burn.text import iso_epoch

# The offline fixture replaces the module attribute. Keep the real function so
# the request path can be tested.
REPORTED = claude._reported


def claimed():
    """Claim Claude's request lease, as a poll does."""
    return quota._leased(claude.CACHE, ClaudeQuota.timeout)


def opened(payload):
    """Return a urlopen-like context manager over a JSON body."""
    return contextlib.closing(io.BytesIO(json.dumps(payload).encode()))

PAYLOAD = {
    "limits": [
        {"kind": "weekly_all", "group": "weekly", "percent": 8, "severity": "normal",
         "resets_at": "2026-09-19T05:59:59+00:00", "scope": None, "is_active": True},
        {"kind": "session", "group": "session", "percent": 2, "severity": "normal",
         "resets_at": "2026-09-15T22:49:59+00:00", "scope": None, "is_active": False},
        {"kind": "weekly_scoped", "group": "weekly", "percent": 6, "severity": "normal",
         "resets_at": "2026-09-19T05:59:59+00:00",
         "scope": {"model": {"id": None, "display_name": "Fable"}}, "is_active": False},
    ],
    "spend": {
        "used": {"amount_minor": 26132, "currency": "USD", "exponent": 2},
        "limit": {"amount_minor": 75000, "currency": "USD", "exponent": 2},
        "enabled": True,
    },
}


def test_session_window_is_first():
    assert [w.name for w in claude._windows(PAYLOAD)] == ["5h", "week", "week"]


def test_scoped_window_has_model_name():
    scoped = [w for w in claude._windows(PAYLOAD) if w.scope]
    assert [(w.scope, w.used_percent) for w in scoped] == [("Fable", 6.0)]


def test_active_window_governs():
    assert [w.used_percent for w in claude._windows(PAYLOAD) if w.active] == [8.0]


def test_reset_time_is_parsed_as_epoch():
    session = claude._windows(PAYLOAD)[0]
    assert session.resets_at == pytest.approx(1789512599.0)


def test_unknown_window_keeps_name_and_is_last():
    payload = {"limits": [{"kind": "lunar", "group": "lunar", "percent": 3}, *PAYLOAD["limits"]]}
    assert [w.name for w in claude._windows(payload)] == ["5h", "week", "week", "lunar"]


def test_malformed_limits_yield_no_windows():
    assert claude._windows({}) == ()
    assert claude._windows({"limits": ["nonsense", None]}) == ()


def test_credits_use_major_currency_units():
    assert claude._spend(PAYLOAD) == Spend(used=261.32, cap=750.0)


def test_disabled_or_missing_credits_return_none():
    assert claude._spend({}) is None
    assert claude._spend({"spend": {**PAYLOAD["spend"], "enabled": False}}) is None
    assert claude._spend({"spend": {"enabled": True}}) is None


def test_zero_cap_gives_zero_percent():
    assert Spend(used=5.0, cap=0.0).used_percent == 0.0


# --------------------------------------------------------------------- token


@pytest.fixture(autouse=True)
def config(monkeypatch, tmp_path):
    """Point Claude Code's config directory at an empty one, off the real token."""
    monkeypatch.delenv("BURN_CLAUDE_CREDENTIALS", raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    return tmp_path / "config"


def credentials(**fields):
    return json.dumps({"claudeAiOauth": {"accessToken": "sk-live", **fields}})


def live(token):
    return credentials(accessToken=token, expiresAt=(time.time() + 3600) * 1000)


def expired(token):
    return credentials(accessToken=token, expiresAt=(time.time() - 1) * 1000)


def stored(directory, document):
    """Write a credentials file as Claude Code names it."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".credentials.json"
    path.write_text(document)
    return path


def linux(monkeypatch):
    monkeypatch.setattr(claude.sys, "platform", "linux")
    monkeypatch.setattr(
        claude.subprocess, "run", lambda *a, **k: pytest.fail("no keychain on Linux")
    )


def keychain(monkeypatch, stdout):
    monkeypatch.setattr(claude.sys, "platform", "darwin")
    monkeypatch.setattr(
        claude.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=stdout, stderr=""),
    )


def test_live_token_is_read_from_keychain(monkeypatch):
    keychain(monkeypatch, credentials(expiresAt=(time.time() + 3600) * 1000))
    assert claude._token() == "sk-live"


def test_expired_token_is_not_refreshed(monkeypatch):
    """Claude Code replaces expired keychain tokens. Do not write a token."""
    keychain(monkeypatch, credentials(expiresAt=(time.time() - 1) * 1000))
    assert claude._token() is None


def test_missing_or_invalid_keychain_item_returns_none(monkeypatch):
    keychain(monkeypatch, "not json")
    assert claude._token() is None
    keychain(monkeypatch, json.dumps({"other": {}}))
    assert claude._token() is None

    def absent(*args, **kwargs):
        raise subprocess.CalledProcessError(44, "security")

    monkeypatch.setattr(claude.subprocess, "run", absent)
    assert claude._token() is None


def test_linux_reads_the_credentials_file(monkeypatch, config):
    linux(monkeypatch)
    stored(config, live("sk-file"))
    assert claude._token() == "sk-file"


@pytest.mark.parametrize("unset", [None, ""])
def test_the_file_is_in_the_home_directory_without_a_config_dir(monkeypatch, tmp_path, unset):
    linux(monkeypatch)
    if unset is None:
        monkeypatch.delenv("CLAUDE_CONFIG_DIR")
    else:
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", unset)
    monkeypatch.setattr(claude.pathlib.Path, "home", lambda: tmp_path / "home")
    stored(tmp_path / "home" / ".claude", live("sk-home"))
    assert claude._token() == "sk-home"


@pytest.mark.parametrize("variable, name", [
    ("CLAUDE_CONFIG_DIR", "~/other"),
    ("BURN_CLAUDE_CREDENTIALS", "~/other/.credentials.json"),
])
def test_a_tilde_in_either_variable_is_the_home_directory(monkeypatch, tmp_path, variable, name):
    linux(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(variable, name)
    stored(tmp_path / "other", live("sk-other"))
    assert claude._token() == "sk-other"
    monkeypatch.setenv(variable, "~no-such-user/x")
    assert claude._token() is None


def test_a_live_keychain_token_wins_over_the_file(monkeypatch, config):
    keychain(monkeypatch, live("sk-keychain"))
    stored(config, live("sk-file"))
    assert claude._token() == "sk-keychain"


@pytest.mark.parametrize("failure", [
    FileNotFoundError("security"),
    subprocess.CalledProcessError(44, "security"),
    subprocess.TimeoutExpired("security", 4.0),
])
def test_a_failed_keychain_lookup_falls_through_to_the_file(monkeypatch, config, failure):
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(claude.sys, "platform", "darwin")
    monkeypatch.setattr(claude.subprocess, "run", fail)
    stored(config, live("sk-file"))
    assert claude._token() == "sk-file"


def test_an_unusable_keychain_item_falls_through_to_the_file(monkeypatch, config):
    stored(config, live("sk-file"))
    for document in ("not json", expired("sk-old")):
        keychain(monkeypatch, document)
        assert claude._token() == "sk-file"


def test_the_named_file_wins_over_every_store(monkeypatch, tmp_path, config):
    keychain(monkeypatch, live("sk-keychain"))
    stored(config, live("sk-file"))
    named = stored(tmp_path / "named", live("sk-named"))
    monkeypatch.setenv("BURN_CLAUDE_CREDENTIALS", str(named))
    assert claude._token() == "sk-named"


def test_an_unusable_named_file_does_not_fall_through(monkeypatch, tmp_path, config):
    """Another store may hold another account. Do not report its quota instead."""
    keychain(monkeypatch, live("sk-keychain"))
    stored(config, live("sk-file"))
    monkeypatch.setenv("BURN_CLAUDE_CREDENTIALS", str(tmp_path / "missing.json"))
    assert claude._token() is None
    monkeypatch.setenv(
        "BURN_CLAUDE_CREDENTIALS", str(stored(tmp_path / "named", expired("sk-old")))
    )
    assert claude._token() is None


@pytest.mark.parametrize("document", [
    "", "not json", "[]", "null", '"text"', "{}",
    json.dumps({"claudeAiOauth": None}),
    json.dumps({"claudeAiOauth": "text"}),
    json.dumps({"claudeAiOauth": {"accessToken": "sk"}}),
    json.dumps({"claudeAiOauth": {"accessToken": "sk", "expiresAt": None}}),
    json.dumps({"claudeAiOauth": {"accessToken": "sk", "expiresAt": "soon"}}),
    json.dumps({"claudeAiOauth": {"accessToken": "sk", "expiresAt": float("nan")}}),
    json.dumps({"claudeAiOauth": {"accessToken": "sk", "expiresAt": 10**400}}),
    *(json.dumps({"claudeAiOauth": {"accessToken": token, "expiresAt": 1e15}})
      for token in (None, "", 7, True, ["sk"], {"sk": 1})),
])
def test_a_malformed_file_gives_no_token(monkeypatch, config, document):
    linux(monkeypatch)
    stored(config, document)
    assert claude._token() is None


def test_an_undecodable_missing_or_expired_file_gives_no_token(monkeypatch, config):
    linux(monkeypatch)
    assert claude._token() is None
    path = stored(config, expired("sk-old"))
    assert claude._token() is None
    path.write_bytes(b"\xff\xfe\x00")
    assert claude._token() is None


def test_reading_a_token_leaves_the_file_untouched(monkeypatch, config):
    linux(monkeypatch)
    path = stored(config, expired("sk-old"))
    before = path.read_bytes(), path.stat().st_mtime_ns
    claude._token()
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(config.iterdir()) == [path]


def test_missing_token_skips_request(monkeypatch):
    monkeypatch.setattr(claude, "_token", lambda: None)
    monkeypatch.setattr(claude.urllib.request, "urlopen", lambda *a, **k: pytest.fail("polled"))
    assert REPORTED(4.0).payload is None


# ------------------------------------------------------------------ deadline


def test_keychain_delay_shortens_the_request(monkeypatch):
    """The keychain read and the request share one deadline.

    Their sum would keep a one-shot command waiting.
    """
    monkeypatch.setattr(claude, "_token", lambda: time.sleep(0.4) or "sk-live")
    allowed = []
    monkeypatch.setattr(
        claude.urllib.request, "urlopen",
        lambda *a, timeout, **k: allowed.append(timeout) or opened(PAYLOAD),
    )
    assert REPORTED(1.0).payload == PAYLOAD
    assert allowed[0] < 0.7, "the request must not restart the deadline"


def test_spent_deadline_skips_the_request(monkeypatch):
    monkeypatch.setattr(claude, "_token", lambda: time.sleep(0.1) or "sk-live")
    monkeypatch.setattr(
        claude.urllib.request, "urlopen", lambda *a, **k: pytest.fail("requested past deadline")
    )
    assert REPORTED(0.05) == quota.Response()


# --------------------------------------------------------- malformed answers


def test_only_objects_are_payloads():
    assert claude._answered({"limits": []}) == {"limits": []}
    assert claude._answered(["nonsense"]) is None
    assert claude._answered("nonsense") is None
    assert claude._answered(None) is None


def test_non_object_answer_leaves_no_reading(monkeypatch):
    """The parser reads an object. Do not pass a list to it."""
    monkeypatch.setattr(claude, "_token", lambda: "sk-live")
    monkeypatch.setattr(claude.urllib.request, "urlopen", lambda *a, **k: opened(["nonsense"]))
    monkeypatch.setattr(claude, "_reported", REPORTED)
    assert ClaudeQuota().poll() is None


def test_unreachable_endpoint_returns_no_quota(monkeypatch):
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response())
    assert ClaudeQuota().poll() is None


def test_reading_contains_windows_credits_and_timestamp(monkeypatch):
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response(PAYLOAD))
    taken = ClaudeQuota().poll()
    assert isinstance(taken, Reading)
    assert taken.spend == Spend(261.32, 750.0)
    assert all(isinstance(w, Quota) for w in taken.windows)
    assert taken.at == pytest.approx(time.time(), abs=5)


# --------------------------------------------------------------------- cache


@pytest.fixture
def polled(monkeypatch):
    """Count requests and return the sample payload."""
    made = []

    def reported(*args):
        made.append(len(made))
        return quota.Response(PAYLOAD)

    monkeypatch.setattr(claude, "_reported", reported)
    return made


def test_reading_survives_cache_round_trip(polled):
    taken = ClaudeQuota().poll()
    assert quota._cached(claude.CACHE) == (taken, 0.0, 0.0)


def test_fresh_cache_skips_request(polled):
    ClaudeQuota().poll()
    ClaudeQuota().poll()
    assert len(polled) == 1, "a second process must not request in this interval"


def test_stale_cache_is_refreshed(polled, monkeypatch):
    ClaudeQuota().poll()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    ClaudeQuota().poll()
    assert len(polled) == 2


def test_unreachable_endpoint_keeps_current_reading(polled, monkeypatch):
    """A failed request does not remove the current reading."""
    taken = ClaudeQuota().poll()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response())
    assert ClaudeQuota().poll() == taken


def test_stale_reading_keeps_windows_but_not_values(
    polled, monkeypatch
):
    """Keep the layout. Do not show stale percentages as current values."""
    taken = ClaudeQuota().poll()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    monkeypatch.setattr(quota, "QUOTA_STALE", 0.0)
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response())
    unread = ClaudeQuota().poll()
    assert unread.pending
    assert unread.windows == taken.windows
    assert dataclasses.replace(unread, pending=False) == taken


def test_corrupt_cache_returns_no_reading(polled):
    ClaudeQuota().poll()
    claude.CACHE.write_text("{ not json")
    assert quota._cached(claude.CACHE) == (None, 0.0, 0.0)
    claude.CACHE.write_text(json.dumps({"at": 1.0, "windows": [{"bogus": 1}]}))
    assert quota._cached(claude.CACHE) == (None, 0.0, 0.0)


def test_unwritable_cache_does_not_break_reading(polled, monkeypatch, tmp_path):
    """The cache is optional. A failed write must not remove the reading."""
    blocked = tmp_path / "blocked"
    blocked.write_text("this is a file, not the cache directory")
    monkeypatch.setattr(claude, "CACHE", blocked / "quota.json")
    assert ClaudeQuota().poll() is not None
    assert quota._cached(claude.CACHE) == (None, 0.0, 0.0)


def test_missing_cache_and_endpoint_return_none(monkeypatch):
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response())
    assert ClaudeQuota().poll() is None


# ---------------------------------------------------------------- rate limits


def refusal(code, retry_after=None):
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return urllib.error.HTTPError(claude.USAGE_URL, code, "refused", headers, None)


def test_rate_limit_wait_uses_retry_after():
    assert claude._patience(refusal(429, "161")) == 161.0
    assert quota._backoff(0.0, 161.0) == 161.0


def test_rate_limit_without_valid_delay_uses_ttl():
    assert claude._patience(refusal(429)) == 0.0
    assert claude._patience(refusal(429, "soon")) == 0.0
    assert quota._backoff(0.0, 0.0) == quota.QUOTA_TTL


def test_rate_limit_delay_is_capped():
    assert quota._backoff(0.0, claude._patience(refusal(429, "999999"))) == quota.MAX_BACKOFF


def test_any_refusal_honors_retry_after():
    assert claude._patience(refusal(500, "600")) == 600.0
    assert claude._patience(refusal(401, "30")) == 30.0


def delay():
    """Seconds from now until the shared record allows the next request."""
    return json.loads(claude.CACHE.read_text())["retry_at"] - time.time()


@pytest.mark.parametrize("failure", [
    refusal(500), refusal(401), urllib.error.URLError("no route"), TimeoutError(),
    ValueError("not json"),
])
def test_every_failure_delays_the_next_process(failure, monkeypatch):
    """Not only 429 and 503: any failure must stop the next run from requesting."""
    monkeypatch.setattr(claude, "_token", lambda: "sk-live")

    def refuse(*args, **kwargs):
        raise failure

    monkeypatch.setattr(claude.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(claude, "_reported", REPORTED)
    assert ClaudeQuota().poll() is None
    monkeypatch.setattr(claude, "_reported", lambda *args: pytest.fail("request made during delay"))
    assert ClaudeQuota().poll() is None
    assert delay() == pytest.approx(quota.QUOTA_TTL, abs=5)


def test_missing_token_delays_the_next_process(monkeypatch):
    monkeypatch.setattr(claude, "_token", lambda: None)
    monkeypatch.setattr(claude, "_reported", REPORTED)
    ClaudeQuota().poll()
    monkeypatch.setattr(claude, "_reported", lambda *args: pytest.fail("request made during delay"))
    ClaudeQuota().poll()


def expire_delay():
    """End the current delay but keep its length, as if it had run out."""
    record = json.loads(claude.CACHE.read_text())
    claude.CACHE.write_text(json.dumps({**record, "retry_at": 0.0}))


def test_failures_double_the_delay_up_to_the_cap():
    """The delay lives in the shared record, so separate processes extend it."""
    seen = []
    for _ in range(5):
        ClaudeQuota().poll()
        seen.append(delay())
        expire_delay()
    ttl, cap = quota.QUOTA_TTL, quota.MAX_BACKOFF
    assert seen == pytest.approx([ttl, 2 * ttl, 4 * ttl, cap, cap], abs=5)


def test_a_longer_server_wait_beats_the_doubled_delay(monkeypatch):
    ClaudeQuota().poll()
    expire_delay()
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response(retry_after=700.0))
    ClaudeQuota().poll()
    assert delay() == pytest.approx(700.0, abs=5)


def test_success_resets_the_delay(monkeypatch):
    for _ in range(3):
        ClaudeQuota().poll()
        expire_delay()
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response(PAYLOAD))
    ClaudeQuota().poll()
    assert quota._cached(claude.CACHE)[1:] == (0.0, 0.0)
    record = json.loads(claude.CACHE.read_text())
    claude.CACHE.write_text(json.dumps({**record, "at": record["at"] - quota.QUOTA_TTL}))
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response())
    ClaudeQuota().poll()
    assert delay() == pytest.approx(quota.QUOTA_TTL, abs=5), "a new failure starts over"


def test_rate_limit_delays_next_process(polled, monkeypatch):
    """The cache applies the delay to later one-shot processes."""
    taken = ClaudeQuota().poll()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response(retry_after=300.0))
    assert ClaudeQuota().poll() == taken

    asked = []
    monkeypatch.setattr(
        claude, "_reported", lambda *args: asked.append(1) or quota.Response(PAYLOAD)
    )
    assert ClaudeQuota().poll() == taken
    assert asked == [], "burn must apply the requested delay to later processes"


def test_rate_limit_wait_expires(polled, monkeypatch):
    ClaudeQuota().poll()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response(retry_after=-1.0))
    ClaudeQuota().poll()
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response(PAYLOAD))
    assert ClaudeQuota().poll().windows, "an expired delay must allow a request"


def test_rate_limit_without_cache_delays_next_run(monkeypatch):
    monkeypatch.setattr(claude, "_reported", lambda *args: quota.Response(retry_after=300.0))
    assert ClaudeQuota().poll() is None
    monkeypatch.setattr(claude, "_reported", lambda *args: pytest.fail("request made during delay"))
    assert ClaudeQuota().poll() is None


# --------------------------------------------------------------------- claim


def test_claim_blocks_a_concurrent_request(polled, monkeypatch):
    """Instances started together can reach the request. The claim allows one request."""
    taken = ClaudeQuota().poll()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    assert claimed(), "the claim must be free after a completed request"
    monkeypatch.setattr(claude, "_reported", lambda *args: pytest.fail("requested under a claim"))
    assert ClaudeQuota().poll() == taken
    quota._release(claude.CACHE)


def test_expired_claim_is_reclaimed(polled, monkeypatch):
    """A dead process must not block later instances."""
    ClaudeQuota().poll()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    assert claimed()
    monkeypatch.setattr(ClaudeQuota, "timeout", 0.0)  # Every claim is older than a request.
    assert ClaudeQuota().poll().windows


def test_failed_request_drops_claim(polled, monkeypatch):
    monkeypatch.setattr(claude, "_reported", lambda *args: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        ClaudeQuota().poll()
    assert claimed(), "a raising request must still drop the claim"


def test_claimant_rereads_the_record_another_process_just_saved(polled, monkeypatch):
    """A process that checked before another one saved must not request again."""
    ClaudeQuota().poll()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    record = json.loads(claude.CACHE.read_text())
    leased = quota._leased

    def raced(*args):
        # Another process failed and saved its delay between the check and the claim.
        claude.CACHE.write_text(json.dumps({**record, "retry_at": time.time() + 300}))
        return leased(*args)

    monkeypatch.setattr(quota, "_leased", raced)
    monkeypatch.setattr(claude, "_reported", lambda *args: pytest.fail("requested during delay"))
    assert ClaudeQuota().poll().windows


WORKER = '''
"""One burn process. Request quota data when all sibling processes are ready."""
import os, pathlib, sys, time
from burn import quota
from burn.adapters import claude

cache, gate, wanted = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
claude.CACHE = cache

def reported(*args):
    (gate / f"request.{os.getpid()}").write_text("")
    time.sleep(0.3)  # A real request takes time. The claim must outlast it.
    return quota.Response({"limits": [{"kind": "session", "group": "session", "percent": 5}]})

claude._reported = reported
(gate / f"ready.{os.getpid()}").write_text("")
while len(list(gate.glob("ready.*"))) < wanted:
    time.sleep(0.005)  # Make the processes cross the cache check together.
claude.ClaudeQuota().poll()
'''


def test_claim_limits_simultaneous_processes(tmp_path):
    """Separate processes can make separate calls. The claim limits them to one request."""
    gate = tmp_path / "gate"
    gate.mkdir()
    worker = tmp_path / "worker.py"
    worker.write_text(WORKER)
    argv = [sys.executable, str(worker), str(tmp_path / "quota.json"), str(gate), "6"]
    running = [subprocess.Popen(argv) for _ in range(6)]
    assert [instance.wait(30) for instance in running] == [0] * 6
    made = list(gate.glob("request.*"))
    assert len(made) == 1, f"{len(made)} of 6 processes requested at once"
    assert not (tmp_path / "quota.lease").exists(), "the claim must not outlive the request"


def test_unusable_cache_does_not_block_request(polled, monkeypatch, tmp_path):
    blocked = tmp_path / "blocked"
    blocked.write_text("this is a file, not the cache directory")
    monkeypatch.setattr(claude, "CACHE", blocked / "quota.json")
    assert claimed() and claimed()


# --------------------------------------------------------------------- shape


def test_cached_shape_is_available_before_request(polled, monkeypatch):
    """The first frame can draw rows without waiting for the network."""
    taken = ClaudeQuota().poll()
    monkeypatch.setattr(claude, "_reported", lambda *args: pytest.fail("requested"))
    monkeypatch.setattr(quota, "QUOTA_STALE", 0.0)
    drawn = ClaudeQuota().cached()
    assert drawn.pending
    assert [w.name for w in drawn.windows] == [w.name for w in taken.windows]


def test_current_shape_carries_values(polled, monkeypatch):
    ClaudeQuota().poll()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)  # Refresh due, but values are still current.
    monkeypatch.setattr(claude, "_reported", lambda *args: pytest.fail("requested"))
    assert not ClaudeQuota().cached().pending


def test_no_shape_exists_before_first_reading():
    assert ClaudeQuota().cached() is None


# ------------------------------------------------------------------ antigravity

# The offline fixture replaces the module attribute. Keep the real function so
# the subprocess path can be tested.
AG_REPORTED = antigravity._reported

AG_USAGE = {
    "status": "SUCCESS",
    "command": {"name": "usage", "data": {"groups": [
        {"name": "Claude and GPT models", "buckets": [
            {"id": "3p-weekly", "window": "weekly", "remaining_fraction": 1},
            {"id": "3p-5h", "window": "5h", "remaining_fraction": 1},
        ]},
        {"name": "Gemini Models", "buckets": [
            {"id": "gemini-weekly", "name": "Weekly Limit Remaining", "window": "weekly",
             "remaining_fraction": 0.9886, "reset_time": "2026-12-18T13:55:56Z"},
            {"id": "gemini-5h", "name": "Five Hour Limit Remaining", "window": "5h",
             "remaining_fraction": 0.9804, "reset_time": "2026-12-11T18:55:56Z"},
        ]},
    ]}},
}
AG_CREDITS = {
    "status": "SUCCESS",
    "command": {"name": "credits", "data": {
        "remaining_credits": 1234, "upgrade_uri": "https://antigravity.google/g1-upgrade",
    }},
}


def ag_windows(answer=AG_USAGE):
    return antigravity._windows(antigravity._data(answer, "usage"))


def test_gemini_windows_come_first_then_by_duration():
    assert [(w.scope, w.name, w.group) for w in ag_windows()] == [
        ("Gemini", "5h", "session"), ("Gemini", "week", "weekly"),
        ("Claude/GPT", "5h", "session"), ("Claude/GPT", "week", "weekly"),
    ]


def test_remaining_fraction_becomes_used_percent():
    five, week, *_ = ag_windows()
    assert five.used_percent == pytest.approx(1.96)
    assert week.used_percent == pytest.approx(1.14)
    assert five.resets_at == iso_epoch("2026-12-11T18:55:56Z")


def test_an_unused_bucket_has_no_reset():
    *_, unused = ag_windows()
    assert (unused.used_percent, unused.resets_at) == (0.0, None)


def test_used_percent_is_clamped():
    answer = json.loads(json.dumps(AG_USAGE))
    buckets = answer["command"]["data"]["groups"][1]["buckets"]
    buckets[0]["remaining_fraction"], buckets[1]["remaining_fraction"] = 1.5, -0.2
    used = {w.name: w.used_percent for w in ag_windows(answer) if w.scope == "Gemini"}
    assert used == {"week": 0.0, "5h": 100.0}


def test_unknown_window_and_group_keep_their_names():
    answer = {"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": [
        {"name": "Future Models", "buckets": [{"window": "daily", "remaining_fraction": 0.5}]},
    ]}}}
    (window,) = ag_windows(answer)
    assert (window.name, window.group, window.scope) == ("daily", "daily", "Future Models")


@pytest.mark.parametrize("answer", [
    None, [], "text", {"status": "ERROR", "command": AG_USAGE["command"]},
    {"status": "SUCCESS"}, {"status": "SUCCESS", "command": {"name": "usage"}},
    {"status": "SUCCESS", "command": {"name": "credits", "data": {"groups": []}}},
])
def test_malformed_usage_answers_have_no_data(answer):
    assert antigravity._data(answer, "usage") is None


def test_usage_without_groups_has_no_windows():
    assert antigravity._windows({"groups": "none"}) is None
    assert antigravity._windows({}) is None


def test_malformed_buckets_are_skipped():
    data = {"groups": [{"name": "Gemini Models", "buckets": [
        "junk", {"window": "5h"}, {"window": "5h", "remaining_fraction": "most"},
        {"window": "5h", "remaining_fraction": True}, {"window": "5h", "remaining_fraction": 0.5},
    ]}, "junk"]}
    assert [w.used_percent for w in antigravity._windows(data)] == [50.0]


def test_credits_are_an_uncapped_balance():
    data = antigravity._data(AG_CREDITS, "credits")
    assert antigravity._credits(data) == quota.Credits(remaining=1234)


@pytest.mark.parametrize("data", [None, {}, {"remaining_credits": "lots"},
                                  {"remaining_credits": None}, {"remaining_credits": False}])
def test_missing_or_invalid_credits_are_unknown(data):
    assert antigravity._credits(data) is None


# ---------------------------------------------------- antigravity subprocesses

FAKE_AGY = """#!/bin/sh
if [ "$1" = usage ]; then
    sleep "${AGY_USAGE_DELAY:-0}"; exec cat "$AGY_DIR/usage.json"
fi
sleep "${AGY_CREDITS_DELAY:-0}"; exec cat "$AGY_DIR/credits.json"
"""


@pytest.fixture
def agy(monkeypatch, tmp_path):
    """Put a scripted ``agy`` first on the PATH. It answers from files in its directory."""
    home = tmp_path / "agy"
    home.mkdir()
    script = home / "agy"
    script.write_text(FAKE_AGY)
    script.chmod(0o755)
    (home / "usage.json").write_text(json.dumps(AG_USAGE))
    (home / "credits.json").write_text(json.dumps(AG_CREDITS))
    monkeypatch.setenv("PATH", f"{home}:{os.environ['PATH']}")
    monkeypatch.setenv("AGY_DIR", str(home))
    monkeypatch.setattr(antigravity, "_reported", AG_REPORTED)
    return home


def test_agy_answers_become_a_reading(agy):
    taken = AntigravityQuota().poll()
    assert [w.scope for w in taken.windows] == ["Gemini", "Gemini", "Claude/GPT", "Claude/GPT"]
    assert taken.credits == quota.Credits(remaining=1234)
    assert taken.spend is None and not taken.pending


def test_both_agy_commands_run_together(agy, monkeypatch):
    monkeypatch.setenv("AGY_USAGE_DELAY", "0.6")
    monkeypatch.setenv("AGY_CREDITS_DELAY", "0.6")
    started = time.monotonic()
    assert AntigravityQuota().poll().credits is not None
    assert time.monotonic() - started < 1.1, "the commands ran one after the other"


def test_failed_credits_keep_the_windows(agy):
    (agy / "credits.json").unlink()
    taken = AntigravityQuota().poll()
    assert len(taken.windows) == 4 and taken.credits is None


def test_late_credits_keep_the_windows(agy, monkeypatch):
    monkeypatch.setattr(AntigravityQuota, "timeout", 0.5)
    monkeypatch.setenv("AGY_CREDITS_DELAY", "5")
    started = time.monotonic()
    taken = AntigravityQuota().poll()
    assert time.monotonic() - started < 3, "a late command must be killed at the deadline"
    assert len(taken.windows) == 4 and taken.credits is None


def test_failed_usage_is_a_failed_poll(agy):
    (agy / "usage.json").write_text(json.dumps({"status": "ERROR"}))
    assert AntigravityQuota().poll() is None
    record = json.loads(antigravity.AG_CACHE.read_text())
    assert record["at"] is None and record["retry_at"] > time.time()


def test_failed_usage_does_not_wait_for_credits(agy, monkeypatch):
    (agy / "usage.json").write_text(json.dumps({"status": "ERROR"}))
    monkeypatch.setenv("AGY_CREDITS_DELAY", "30")
    started = time.monotonic()
    assert AntigravityQuota().poll() is None
    assert time.monotonic() - started < 2, "credits were awaited after usage failed"


def test_late_usage_is_a_failed_poll(agy, monkeypatch):
    monkeypatch.setattr(AntigravityQuota, "timeout", 0.3)
    monkeypatch.setenv("AGY_USAGE_DELAY", "5")
    assert AntigravityQuota().poll() is None


def test_without_agy_nothing_is_run_or_delayed(monkeypatch):
    monkeypatch.setattr(antigravity.shutil, "which", lambda name: None)
    monkeypatch.setattr(antigravity, "_reported", lambda *args: pytest.fail("agy was run"))
    assert AntigravityQuota().poll() is None
    assert not antigravity.AG_CACHE.exists(), "a missing agy is not a failure to back off from"


# ------------------------------------------------------ antigravity cache


@pytest.fixture
def ag_polled(monkeypatch):
    """Count agy polls and answer with the sample payload."""
    made = []
    payload = {
        "usage": antigravity._data(AG_USAGE, "usage"),
        "credits": antigravity._data(AG_CREDITS, "credits"),
    }

    def reported(*args):
        made.append(len(made))
        return quota.Response(payload)

    monkeypatch.setattr(antigravity.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(antigravity, "_reported", reported)
    return made


def test_credits_survive_the_cache_round_trip(ag_polled):
    taken = AntigravityQuota().poll()
    assert quota._cached(antigravity.AG_CACHE) == (taken, 0.0, 0.0)
    assert AntigravityQuota().cached() == taken


def test_fresh_antigravity_cache_skips_agy(ag_polled):
    AntigravityQuota().poll()
    AntigravityQuota().poll()
    assert ag_polled == [0]


def test_antigravity_failure_backs_off_and_keeps_the_reading(ag_polled, monkeypatch):
    taken = AntigravityQuota().poll()
    record = json.loads(antigravity.AG_CACHE.read_text())
    antigravity.AG_CACHE.write_text(json.dumps({**record, "at": record["at"] - quota.QUOTA_TTL}))
    monkeypatch.setattr(antigravity, "_reported", lambda *args: quota.Response())
    assert AntigravityQuota().poll().windows == taken.windows
    assert json.loads(antigravity.AG_CACHE.read_text())["retry_at"] > time.time()


def test_the_sources_keep_separate_caches_and_claims(ag_polled, polled):
    AntigravityQuota().poll()
    ClaudeQuota().poll()
    assert ag_polled == [0] and polled == [0]
    assert claude.CACHE != antigravity.AG_CACHE
    assert quota._cached(claude.CACHE)[0].credits is None
    assert quota._cached(antigravity.AG_CACHE)[0].spend is None


def test_antigravity_claim_outlasts_its_longer_deadline(ag_polled, monkeypatch):
    lease = antigravity.AG_CACHE.with_suffix(".lease")
    lease.parent.mkdir(parents=True, exist_ok=True)
    lease.touch()
    stamp = time.time() - ClaudeQuota.timeout * 2 - 1  # expired for Claude, not for agy
    os.utime(lease, (stamp, stamp))
    assert AntigravityQuota().poll() is None and ag_polled == []


def test_an_old_cache_without_credits_still_reads(monkeypatch):
    antigravity.AG_CACHE.parent.mkdir(parents=True, exist_ok=True)
    antigravity.AG_CACHE.write_text(json.dumps({"at": time.time(), "windows": [], "spend": None}))
    assert AntigravityQuota().cached().credits is None


# --------------------------------------------------------------------- service


def fake_reading(percent):
    return Reading(at=0.0, windows=(Quota(name="5h", group="session", used_percent=percent),))


class Account:
    """A quota adapter with scripted answers. An exception is raised, a callable called."""

    timeout = 5.0

    def __init__(self, source, *answers, cached=None):
        self.source, self.answers, self.saved, self.polls = source, list(answers), cached, 0

    def cached(self):
        return self.saved

    def poll(self, stop=None):
        self.polls += 1
        answer = self.answers.pop(0) if self.answers else None
        if isinstance(answer, Exception):
            raise answer
        return answer(stop) if callable(answer) else answer


def used(readings, source=Source.CLAUDE):
    return readings[source].windows[0].used_percent


def test_a_settled_poll_reports_every_account_in_order():
    accounts = Account(Source.CLAUDE, lambda stop: time.sleep(0.1) or fake_reading(1.0)), Account(
        Source.ANTIGRAVITY, fake_reading(2.0)
    )
    with QuotaService(accounts) as quotas:
        readings = quotas.poll(settle=5.0)
    assert list(readings) == [Source.CLAUDE, Source.ANTIGRAVITY]
    assert (used(readings), used(readings, Source.ANTIGRAVITY)) == (1.0, 2.0)


def test_accounts_are_polled_at_the_same_time():
    """Each waits for the other to start, so in sequence neither could answer."""
    both = threading.Barrier(2, timeout=5)
    accounts = [
        Account(source, lambda stop: both.wait() is not None and fake_reading(1.0))
        for source in (Source.CLAUDE, Source.ANTIGRAVITY)
    ]
    with QuotaService(accounts) as quotas:
        assert len(quotas.poll(settle=5.0)) == 2


def test_an_account_is_not_polled_for_each_frame():
    account = Account(Source.CLAUDE, *(fake_reading(float(n)) for n in range(5)))
    with QuotaService([account]) as quotas:
        for _ in range(5):
            quotas.poll(settle=5.0)
    assert account.polls == 1, "refreshes must not set the request interval"


def test_a_failed_poll_keeps_that_accounts_last_reading(monkeypatch):
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    steady = Account(Source.CLAUDE, fake_reading(10.0), fake_reading(20.0), fake_reading(30.0))
    failing = Account(Source.ANTIGRAVITY, fake_reading(7.0), None, RuntimeError("network error"))
    with QuotaService([steady, failing]) as quotas:
        for _ in range(3):
            readings = quotas.poll(settle=5.0)
    assert (used(readings), used(readings, Source.ANTIGRAVITY)) == (30.0, 7.0)
    assert failing.polls == 3


def test_a_first_poll_that_raises_reports_nothing():
    with QuotaService([Account(Source.CLAUDE, RuntimeError("network error"))]) as quotas:
        assert quotas.poll(settle=5.0) == {}


def test_without_remote_nothing_is_polled():
    account = Account(Source.CLAUDE, fake_reading(1.0), cached=fake_reading(2.0))
    with QuotaService([account], remote=False) as quotas:
        assert quotas.poll(settle=5.0) == {}
        assert used(quotas.cached()) == 2.0, "reading the cache asks nobody"
    assert account.polls == 0


def test_cached_never_polls():
    accounts = Account(Source.CLAUDE, cached=fake_reading(4.0)), Account(Source.ANTIGRAVITY)
    with QuotaService(accounts) as quotas:
        assert quotas.cached() == {Source.CLAUDE: fake_reading(4.0)}
    assert [account.polls for account in accounts] == [0, 0]


def test_the_wait_for_a_poll_ends_at_the_deadline_and_a_later_call_has_its_answer():
    release = threading.Event()
    account = Account(
        Source.CLAUDE, lambda stop: release.wait(5) and fake_reading(3.0), cached=fake_reading(4.0)
    )
    with QuotaService([account]) as quotas:
        started = time.monotonic()
        assert used(quotas.poll()) == 4.0, "the cached shape stands in"
        assert time.monotonic() - started < 0.05, "without settle, a poll never waits"
        assert used(quotas.poll(settle=0.05)) == 4.0
        assert time.monotonic() - started < 2
        release.set()
        assert used(quotas.poll(settle=5.0)) == 3.0
    assert account.polls == 1, "a missed deadline must not start a second request"


def test_close_does_not_wait_for_a_blocked_request():
    release = threading.Event()
    quotas = QuotaService([Account(Source.CLAUDE, lambda stop: release.wait(30))])
    quotas.poll()
    started = time.monotonic()
    quotas.close()
    assert time.monotonic() - started < 1
    release.set()


def test_a_closed_service_starts_nothing():
    account = Account(Source.CLAUDE, fake_reading(1.0))
    quotas = QuotaService([account])
    quotas.close()
    quotas.close()
    assert quotas.poll(settle=5.0) == {} and account.polls == 0


# ----------------------------------------------------------- stopping mid-request


def alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def eventually(check, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not (found := check()) and time.monotonic() < deadline:
        time.sleep(0.01)
    return found


SLOW_AGY = """#!/bin/sh
sleep 60 &
echo "$$ $!" > "$AGY_DIR/pids.$1.tmp"
mv "$AGY_DIR/pids.$1.tmp" "$AGY_DIR/pids.$1"
wait
"""


@pytest.fixture
def slow_agy(agy):
    """An ``agy`` that hangs, with a child of its own holding the output pipe."""
    (agy / "agy").write_text(SLOW_AGY)

    def pids():
        files = [agy / "pids.usage", agy / "pids.-p"]
        if not all(file.exists() for file in files):
            return []
        return [int(pid) for file in files for pid in file.read_text().split()]

    return pids


def test_close_kills_agy_and_its_children_at_once(slow_agy):
    quotas = QuotaService([AntigravityQuota()])
    quotas.poll()
    running = eventually(slow_agy)
    assert len(running) == 4 and all(map(alive, running))
    started = time.monotonic()
    quotas.close()
    assert time.monotonic() - started < 1
    assert eventually(lambda: not any(map(alive, running)))


def test_a_poll_cut_short_by_close_delays_nobody(slow_agy):
    """Quitting is not a failed request: the next burn must be free to ask at once."""
    quotas = QuotaService([AntigravityQuota()])
    quotas.poll()
    assert eventually(slow_agy)
    quotas.close()
    assert not antigravity.AG_CACHE.exists(), "no backoff was saved"
    assert not antigravity.AG_CACHE.with_suffix(".lease").exists(), "the claim was released"


def test_a_stop_between_the_answers_does_not_save_the_credits_as_unknown(agy, monkeypatch):
    monkeypatch.setenv("AGY_CREDITS_DELAY", "30")
    stop = Stop()
    threading.Timer(0.5, stop.set).start()
    assert AntigravityQuota().poll(stop) is None
    assert not antigravity.AG_CACHE.exists()


ACCOUNTS = [(claude, ClaudeQuota(), "CACHE"), (antigravity, AntigravityQuota(), "AG_CACHE")]


@pytest.mark.parametrize(("module", "account", "cache"), ACCOUNTS, ids=["claude", "antigravity"])
def test_nothing_starts_once_stopped(module, account, cache, agy, monkeypatch):
    """Not even a claim: the process may exit before it can release one."""
    stop, started = Stop(), []
    stop.set()
    monkeypatch.setattr(quota, "_leased", lambda *args: started.append("claim") or True)
    monkeypatch.setattr(
        module, "_reported", lambda *args: started.append("request") or quota.Response()
    )
    assert account.poll(stop) is None
    assert started == []
    assert not getattr(module, cache).with_suffix(".lease").exists()


@pytest.mark.parametrize(("module", "account", "cache"), ACCOUNTS, ids=["claude", "antigravity"])
def test_a_stop_during_the_claim_releases_it_without_a_request(
    module, account, cache, agy, monkeypatch
):
    stop, claimed, requests = Stop(), [], []
    claim = quota._leased

    def stopped(*args):
        claimed.append(claim(*args))
        stop.set()
        return claimed[-1]

    monkeypatch.setattr(quota, "_leased", stopped)
    monkeypatch.setattr(module, "_reported", lambda *args: requests.append(1) or quota.Response())
    assert account.poll(stop) is None
    assert claimed == [True] and requests == []
    assert not getattr(module, cache).with_suffix(".lease").exists()
    assert not getattr(module, cache).exists(), "no backoff was saved"


QUITTER = """
import time
from burn.model import Source
from burn.quota import QuotaService

class Blocked:
    source, timeout = Source.CLAUDE, 30.0
    def cached(self): return None
    def poll(self, stop=None): time.sleep(30)

with QuotaService([Blocked()]) as quotas:
    quotas.poll()
"""


def test_a_blocked_request_does_not_hold_up_the_exit_of_the_process():
    """The interpreter joins an executor's threads as it exits; these it must not."""
    started = time.monotonic()
    subprocess.run([sys.executable, "-c", QUITTER], check=True, timeout=20)
    assert time.monotonic() - started < 5
