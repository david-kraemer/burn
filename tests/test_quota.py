"""Parse Claude quota data. Do not estimate missing values."""

import contextlib
import dataclasses
import io
import json
import os
import subprocess
import sys
import time
import urllib.error

import pytest

from burn import quota
from burn.model import Quota, Reading, Spend

# The offline fixture replaces the module attribute. Keep the real function so
# the request path can be tested.
REPORTED = quota._reported


def claimed():
    """Claim Claude's request lease, as quota_reading does."""
    return quota._leased(quota.CACHE, quota.QUOTA_TIMEOUT)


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
    assert [w.name for w in quota._windows(PAYLOAD)] == ["5h", "week", "week"]


def test_scoped_window_has_model_name():
    scoped = [w for w in quota._windows(PAYLOAD) if w.scope]
    assert [(w.scope, w.used_percent) for w in scoped] == [("Fable", 6.0)]


def test_active_window_governs():
    assert [w.used_percent for w in quota._windows(PAYLOAD) if w.active] == [8.0]


def test_reset_time_is_parsed_as_epoch():
    session = quota._windows(PAYLOAD)[0]
    assert session.resets_at == pytest.approx(1789512599.0)


def test_unknown_window_keeps_name_and_is_last():
    payload = {"limits": [{"kind": "lunar", "group": "lunar", "percent": 3}, *PAYLOAD["limits"]]}
    assert [w.name for w in quota._windows(payload)] == ["5h", "week", "week", "lunar"]


def test_malformed_limits_yield_no_windows():
    assert quota._windows({}) == ()
    assert quota._windows({"limits": ["nonsense", None]}) == ()


def test_credits_use_major_currency_units():
    assert quota._spend(PAYLOAD) == Spend(used=261.32, cap=750.0)


def test_disabled_or_missing_credits_return_none():
    assert quota._spend({}) is None
    assert quota._spend({"spend": {**PAYLOAD["spend"], "enabled": False}}) is None
    assert quota._spend({"spend": {"enabled": True}}) is None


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
    monkeypatch.setattr(quota.sys, "platform", "linux")
    monkeypatch.setattr(
        quota.subprocess, "run", lambda *a, **k: pytest.fail("no keychain on Linux")
    )


def keychain(monkeypatch, stdout):
    monkeypatch.setattr(quota.sys, "platform", "darwin")
    monkeypatch.setattr(
        quota.subprocess, "run",
        lambda *a, **k: subprocess.CompletedProcess(a, 0, stdout=stdout, stderr=""),
    )


def test_live_token_is_read_from_keychain(monkeypatch):
    keychain(monkeypatch, credentials(expiresAt=(time.time() + 3600) * 1000))
    assert quota._token() == "sk-live"


def test_expired_token_is_not_refreshed(monkeypatch):
    """Claude Code replaces expired keychain tokens. Do not write a token."""
    keychain(monkeypatch, credentials(expiresAt=(time.time() - 1) * 1000))
    assert quota._token() is None


def test_missing_or_invalid_keychain_item_returns_none(monkeypatch):
    keychain(monkeypatch, "not json")
    assert quota._token() is None
    keychain(monkeypatch, json.dumps({"other": {}}))
    assert quota._token() is None

    def absent(*args, **kwargs):
        raise subprocess.CalledProcessError(44, "security")

    monkeypatch.setattr(quota.subprocess, "run", absent)
    assert quota._token() is None


def test_linux_reads_the_credentials_file(monkeypatch, config):
    linux(monkeypatch)
    stored(config, live("sk-file"))
    assert quota._token() == "sk-file"


@pytest.mark.parametrize("unset", [None, ""])
def test_the_file_is_in_the_home_directory_without_a_config_dir(monkeypatch, tmp_path, unset):
    linux(monkeypatch)
    if unset is None:
        monkeypatch.delenv("CLAUDE_CONFIG_DIR")
    else:
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", unset)
    monkeypatch.setattr(quota.pathlib.Path, "home", lambda: tmp_path / "home")
    stored(tmp_path / "home" / ".claude", live("sk-home"))
    assert quota._token() == "sk-home"


@pytest.mark.parametrize("variable, name", [
    ("CLAUDE_CONFIG_DIR", "~/other"),
    ("BURN_CLAUDE_CREDENTIALS", "~/other/.credentials.json"),
])
def test_a_tilde_in_either_variable_is_the_home_directory(monkeypatch, tmp_path, variable, name):
    linux(monkeypatch)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(variable, name)
    stored(tmp_path / "other", live("sk-other"))
    assert quota._token() == "sk-other"
    monkeypatch.setenv(variable, "~no-such-user/x")
    assert quota._token() is None


def test_a_live_keychain_token_wins_over_the_file(monkeypatch, config):
    keychain(monkeypatch, live("sk-keychain"))
    stored(config, live("sk-file"))
    assert quota._token() == "sk-keychain"


@pytest.mark.parametrize("failure", [
    FileNotFoundError("security"),
    subprocess.CalledProcessError(44, "security"),
    subprocess.TimeoutExpired("security", 4.0),
])
def test_a_failed_keychain_lookup_falls_through_to_the_file(monkeypatch, config, failure):
    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(quota.sys, "platform", "darwin")
    monkeypatch.setattr(quota.subprocess, "run", fail)
    stored(config, live("sk-file"))
    assert quota._token() == "sk-file"


def test_an_unusable_keychain_item_falls_through_to_the_file(monkeypatch, config):
    stored(config, live("sk-file"))
    for document in ("not json", expired("sk-old")):
        keychain(monkeypatch, document)
        assert quota._token() == "sk-file"


def test_the_named_file_wins_over_every_store(monkeypatch, tmp_path, config):
    keychain(monkeypatch, live("sk-keychain"))
    stored(config, live("sk-file"))
    named = stored(tmp_path / "named", live("sk-named"))
    monkeypatch.setenv("BURN_CLAUDE_CREDENTIALS", str(named))
    assert quota._token() == "sk-named"


def test_an_unusable_named_file_does_not_fall_through(monkeypatch, tmp_path, config):
    """Another store may hold another account. Do not report its quota instead."""
    keychain(monkeypatch, live("sk-keychain"))
    stored(config, live("sk-file"))
    monkeypatch.setenv("BURN_CLAUDE_CREDENTIALS", str(tmp_path / "missing.json"))
    assert quota._token() is None
    monkeypatch.setenv(
        "BURN_CLAUDE_CREDENTIALS", str(stored(tmp_path / "named", expired("sk-old")))
    )
    assert quota._token() is None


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
    assert quota._token() is None


def test_an_undecodable_missing_or_expired_file_gives_no_token(monkeypatch, config):
    linux(monkeypatch)
    assert quota._token() is None
    path = stored(config, expired("sk-old"))
    assert quota._token() is None
    path.write_bytes(b"\xff\xfe\x00")
    assert quota._token() is None


def test_reading_a_token_leaves_the_file_untouched(monkeypatch, config):
    linux(monkeypatch)
    path = stored(config, expired("sk-old"))
    before = path.read_bytes(), path.stat().st_mtime_ns
    quota._token()
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(config.iterdir()) == [path]


def test_missing_token_skips_request(monkeypatch):
    monkeypatch.setattr(quota, "_token", lambda: None)
    monkeypatch.setattr(quota.urllib.request, "urlopen", lambda *a, **k: pytest.fail("polled"))
    assert REPORTED().payload is None


# ------------------------------------------------------------------ deadline


def test_keychain_delay_shortens_the_request(monkeypatch):
    """The keychain read and the request share one deadline.

    Quitting cannot cancel this work. Their sum would delay the terminal.
    """
    monkeypatch.setattr(quota, "QUOTA_TIMEOUT", 1.0)
    monkeypatch.setattr(quota, "_token", lambda: time.sleep(0.4) or "sk-live")
    allowed = []
    monkeypatch.setattr(
        quota.urllib.request, "urlopen",
        lambda *a, timeout, **k: allowed.append(timeout) or opened(PAYLOAD),
    )
    assert REPORTED().payload == PAYLOAD
    assert allowed[0] < 0.7, "the request must not restart the deadline"


def test_spent_deadline_skips_the_request(monkeypatch):
    monkeypatch.setattr(quota, "QUOTA_TIMEOUT", 0.05)
    monkeypatch.setattr(quota, "_token", lambda: time.sleep(0.1) or "sk-live")
    monkeypatch.setattr(
        quota.urllib.request, "urlopen", lambda *a, **k: pytest.fail("requested past deadline")
    )
    assert REPORTED() == quota.Response()


# --------------------------------------------------------- malformed answers


def test_only_objects_are_payloads():
    assert quota._answered({"limits": []}) == {"limits": []}
    assert quota._answered(["nonsense"]) is None
    assert quota._answered("nonsense") is None
    assert quota._answered(None) is None


def test_non_object_answer_leaves_no_reading(monkeypatch):
    """The parser reads an object. Do not pass a list to it."""
    monkeypatch.setattr(quota, "_token", lambda: "sk-live")
    monkeypatch.setattr(quota.urllib.request, "urlopen", lambda *a, **k: opened(["nonsense"]))
    monkeypatch.setattr(quota, "_reported", REPORTED)
    assert quota.quota_reading() is None


def test_unreachable_endpoint_returns_no_quota(monkeypatch):
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response())
    assert quota.quota_reading() is None


def test_reading_contains_windows_credits_and_timestamp(monkeypatch):
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response(PAYLOAD))
    taken = quota.quota_reading()
    assert isinstance(taken, Reading)
    assert taken.spend == Spend(261.32, 750.0)
    assert all(isinstance(w, Quota) for w in taken.windows)
    assert taken.at == pytest.approx(time.time(), abs=5)


# --------------------------------------------------------------------- cache


@pytest.fixture
def polled(monkeypatch):
    """Count requests and return the sample payload."""
    made = []

    def reported():
        made.append(len(made))
        return quota.Response(PAYLOAD)

    monkeypatch.setattr(quota, "_reported", reported)
    return made


def test_reading_survives_cache_round_trip(polled):
    taken = quota.quota_reading()
    assert quota._cached(quota.CACHE) == (taken, 0.0, 0.0)


def test_fresh_cache_skips_request(polled):
    quota.quota_reading()
    quota.quota_reading()
    assert len(polled) == 1, "a second process must not request in this interval"


def test_stale_cache_is_refreshed(polled, monkeypatch):
    quota.quota_reading()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    quota.quota_reading()
    assert len(polled) == 2


def test_unreachable_endpoint_keeps_current_reading(polled, monkeypatch):
    """A failed request does not remove the current reading."""
    taken = quota.quota_reading()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response())
    assert quota.quota_reading() == taken


def test_stale_reading_keeps_windows_but_not_values(
    polled, monkeypatch
):
    """Keep the layout. Do not show stale percentages as current values."""
    taken = quota.quota_reading()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    monkeypatch.setattr(quota, "QUOTA_STALE", 0.0)
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response())
    unread = quota.quota_reading()
    assert unread.pending
    assert unread.windows == taken.windows
    assert dataclasses.replace(unread, pending=False) == taken


def test_corrupt_cache_returns_no_reading(polled):
    quota.quota_reading()
    quota.CACHE.write_text("{ not json")
    assert quota._cached(quota.CACHE) == (None, 0.0, 0.0)
    quota.CACHE.write_text(json.dumps({"at": 1.0, "windows": [{"bogus": 1}]}))
    assert quota._cached(quota.CACHE) == (None, 0.0, 0.0)


def test_unwritable_cache_does_not_break_reading(polled, monkeypatch, tmp_path):
    """The cache is optional. A failed write must not remove the reading."""
    blocked = tmp_path / "blocked"
    blocked.write_text("this is a file, not the cache directory")
    monkeypatch.setattr(quota, "CACHE", blocked / "quota.json")
    assert quota.quota_reading() is not None
    assert quota._cached(quota.CACHE) == (None, 0.0, 0.0)


def test_missing_cache_and_endpoint_return_none(monkeypatch):
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response())
    assert quota.quota_reading() is None


# ---------------------------------------------------------------- rate limits


def refusal(code, retry_after=None):
    headers = {} if retry_after is None else {"Retry-After": retry_after}
    return urllib.error.HTTPError(quota.USAGE_URL, code, "refused", headers, None)


def test_rate_limit_wait_uses_retry_after():
    assert quota._patience(refusal(429, "161")) == 161.0
    assert quota._backoff(0.0, 161.0) == 161.0


def test_rate_limit_without_valid_delay_uses_ttl():
    assert quota._patience(refusal(429)) == 0.0
    assert quota._patience(refusal(429, "soon")) == 0.0
    assert quota._backoff(0.0, 0.0) == quota.QUOTA_TTL


def test_rate_limit_delay_is_capped():
    assert quota._backoff(0.0, quota._patience(refusal(429, "999999"))) == quota.MAX_BACKOFF


def test_any_refusal_honors_retry_after():
    assert quota._patience(refusal(500, "600")) == 600.0
    assert quota._patience(refusal(401, "30")) == 30.0


def delay():
    """Seconds from now until the shared record allows the next request."""
    return json.loads(quota.CACHE.read_text())["retry_at"] - time.time()


@pytest.mark.parametrize("failure", [
    refusal(500), refusal(401), urllib.error.URLError("no route"), TimeoutError(),
    ValueError("not json"),
])
def test_every_failure_delays_the_next_process(failure, monkeypatch):
    """Not only 429 and 503: any failure must stop the next run from requesting."""
    monkeypatch.setattr(quota, "_token", lambda: "sk-live")

    def refuse(*args, **kwargs):
        raise failure

    monkeypatch.setattr(quota.urllib.request, "urlopen", refuse)
    monkeypatch.setattr(quota, "_reported", REPORTED)
    assert quota.quota_reading() is None
    monkeypatch.setattr(quota, "_reported", lambda: pytest.fail("request made during delay"))
    assert quota.quota_reading() is None
    assert delay() == pytest.approx(quota.QUOTA_TTL, abs=5)


def test_missing_token_delays_the_next_process(monkeypatch):
    monkeypatch.setattr(quota, "_token", lambda: None)
    monkeypatch.setattr(quota, "_reported", REPORTED)
    quota.quota_reading()
    monkeypatch.setattr(quota, "_reported", lambda: pytest.fail("request made during delay"))
    quota.quota_reading()


def expire_delay():
    """End the current delay but keep its length, as if it had run out."""
    record = json.loads(quota.CACHE.read_text())
    quota.CACHE.write_text(json.dumps({**record, "retry_at": 0.0}))


def test_failures_double_the_delay_up_to_the_cap():
    """The delay lives in the shared record, so separate processes extend it."""
    seen = []
    for _ in range(5):
        quota.quota_reading()
        seen.append(delay())
        expire_delay()
    ttl, cap = quota.QUOTA_TTL, quota.MAX_BACKOFF
    assert seen == pytest.approx([ttl, 2 * ttl, 4 * ttl, cap, cap], abs=5)


def test_a_longer_server_wait_beats_the_doubled_delay(monkeypatch):
    quota.quota_reading()
    expire_delay()
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response(retry_after=700.0))
    quota.quota_reading()
    assert delay() == pytest.approx(700.0, abs=5)


def test_success_resets_the_delay(monkeypatch):
    for _ in range(3):
        quota.quota_reading()
        expire_delay()
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response(PAYLOAD))
    quota.quota_reading()
    assert quota._cached(quota.CACHE)[1:] == (0.0, 0.0)
    record = json.loads(quota.CACHE.read_text())
    quota.CACHE.write_text(json.dumps({**record, "at": record["at"] - quota.QUOTA_TTL}))
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response())
    quota.quota_reading()
    assert delay() == pytest.approx(quota.QUOTA_TTL, abs=5), "a new failure starts over"


def test_rate_limit_delays_next_process(polled, monkeypatch):
    """The cache applies the delay to later one-shot processes."""
    taken = quota.quota_reading()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response(retry_after=300.0))
    assert quota.quota_reading() == taken

    asked = []
    monkeypatch.setattr(quota, "_reported", lambda: asked.append(1) or quota.Response(PAYLOAD))
    assert quota.quota_reading() == taken
    assert asked == [], "burn must apply the requested delay to later processes"


def test_rate_limit_wait_expires(polled, monkeypatch):
    quota.quota_reading()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response(retry_after=-1.0))
    quota.quota_reading()
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response(PAYLOAD))
    assert quota.quota_reading().windows, "an expired delay must allow a request"


def test_rate_limit_without_cache_delays_next_run(monkeypatch):
    monkeypatch.setattr(quota, "_reported", lambda: quota.Response(retry_after=300.0))
    assert quota.quota_reading() is None
    monkeypatch.setattr(quota, "_reported", lambda: pytest.fail("request made during delay"))
    assert quota.quota_reading() is None


# --------------------------------------------------------------------- claim


def test_claim_blocks_a_concurrent_request(polled, monkeypatch):
    """Instances started together can reach the request. The claim allows one request."""
    taken = quota.quota_reading()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    assert claimed(), "the claim must be free after a completed request"
    monkeypatch.setattr(quota, "_reported", lambda: pytest.fail("requested under a claim"))
    assert quota.quota_reading() == taken
    quota._release(quota.CACHE)


def test_expired_claim_is_reclaimed(polled, monkeypatch):
    """A dead process must not block later instances."""
    quota.quota_reading()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    assert claimed()
    monkeypatch.setattr(quota, "QUOTA_TIMEOUT", 0.0)  # Every claim is older than a request.
    assert quota.quota_reading().windows


def test_failed_request_drops_claim(polled, monkeypatch):
    monkeypatch.setattr(quota, "_reported", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        quota.quota_reading()
    assert claimed(), "a raising request must still drop the claim"


def test_claimant_rereads_the_record_another_process_just_saved(polled, monkeypatch):
    """A process that checked before another one saved must not request again."""
    quota.quota_reading()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)
    record = json.loads(quota.CACHE.read_text())
    leased = quota._leased

    def raced(*args):
        # Another process failed and saved its delay between the check and the claim.
        quota.CACHE.write_text(json.dumps({**record, "retry_at": time.time() + 300}))
        return leased(*args)

    monkeypatch.setattr(quota, "_leased", raced)
    monkeypatch.setattr(quota, "_reported", lambda: pytest.fail("requested during delay"))
    assert quota.quota_reading().windows


WORKER = '''
"""One burn process. Request quota data when all sibling processes are ready."""
import os, pathlib, sys, time
from burn import quota

cache, gate, wanted = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), int(sys.argv[3])
quota.CACHE = cache

def reported():
    (gate / f"request.{os.getpid()}").write_text("")
    time.sleep(0.3)  # A real request takes time. The claim must outlast it.
    return quota.Response({"limits": [{"kind": "session", "group": "session", "percent": 5}]})

quota._reported = reported
(gate / f"ready.{os.getpid()}").write_text("")
while len(list(gate.glob("ready.*"))) < wanted:
    time.sleep(0.005)  # Make the processes cross the cache check together.
quota.quota_reading()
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
    monkeypatch.setattr(quota, "CACHE", blocked / "quota.json")
    assert claimed() and claimed()


# --------------------------------------------------------------------- shape


def test_cached_shape_is_available_before_request(polled, monkeypatch):
    """The first frame can draw rows without waiting for the network."""
    taken = quota.quota_reading()
    monkeypatch.setattr(quota, "_reported", lambda: pytest.fail("shape requested from network"))
    monkeypatch.setattr(quota, "QUOTA_STALE", 0.0)
    drawn = quota.quota_shape()
    assert drawn.pending
    assert [w.name for w in drawn.windows] == [w.name for w in taken.windows]


def test_current_shape_carries_values(polled, monkeypatch):
    quota.quota_reading()
    monkeypatch.setattr(quota, "QUOTA_TTL", 0.0)  # Refresh due, but values are still current.
    monkeypatch.setattr(quota, "_reported", lambda: pytest.fail("shape requested from network"))
    assert not quota.quota_shape().pending


def test_no_shape_exists_before_first_reading():
    assert quota.quota_shape() is None


# ------------------------------------------------------------------ antigravity

# The offline fixture replaces the module attribute. Keep the real function so
# the subprocess path can be tested.
AG_REPORTED = quota._ag_reported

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
    return quota._ag_windows(quota._ag_data(answer, "usage"))


def test_gemini_windows_come_first_then_by_duration():
    assert [(w.scope, w.name, w.group) for w in ag_windows()] == [
        ("Gemini", "5h", "session"), ("Gemini", "week", "weekly"),
        ("Claude/GPT", "5h", "session"), ("Claude/GPT", "week", "weekly"),
    ]


def test_remaining_fraction_becomes_used_percent():
    five, week, *_ = ag_windows()
    assert five.used_percent == pytest.approx(1.96)
    assert week.used_percent == pytest.approx(1.14)
    assert five.resets_at == quota.iso_epoch("2026-12-11T18:55:56Z")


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
    assert quota._ag_data(answer, "usage") is None


def test_usage_without_groups_has_no_windows():
    assert quota._ag_windows({"groups": "none"}) is None
    assert quota._ag_windows({}) is None


def test_malformed_buckets_are_skipped():
    data = {"groups": [{"name": "Gemini Models", "buckets": [
        "junk", {"window": "5h"}, {"window": "5h", "remaining_fraction": "most"},
        {"window": "5h", "remaining_fraction": True}, {"window": "5h", "remaining_fraction": 0.5},
    ]}, "junk"]}
    assert [w.used_percent for w in quota._ag_windows(data)] == [50.0]


def test_credits_are_an_uncapped_balance():
    data = quota._ag_data(AG_CREDITS, "credits")
    assert quota._ag_credits(data) == quota.Credits(remaining=1234)


@pytest.mark.parametrize("data", [None, {}, {"remaining_credits": "lots"},
                                  {"remaining_credits": None}, {"remaining_credits": False}])
def test_missing_or_invalid_credits_are_unknown(data):
    assert quota._ag_credits(data) is None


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
    monkeypatch.setattr(quota, "_ag_reported", AG_REPORTED)
    return home


def test_agy_answers_become_a_reading(agy):
    taken = quota.ag_reading()
    assert [w.scope for w in taken.windows] == ["Gemini", "Gemini", "Claude/GPT", "Claude/GPT"]
    assert taken.credits == quota.Credits(remaining=1234)
    assert taken.spend is None and not taken.pending


def test_both_agy_commands_run_together(agy, monkeypatch):
    monkeypatch.setenv("AGY_USAGE_DELAY", "0.6")
    monkeypatch.setenv("AGY_CREDITS_DELAY", "0.6")
    started = time.monotonic()
    assert quota.ag_reading().credits is not None
    assert time.monotonic() - started < 1.1, "the commands ran one after the other"


def test_failed_credits_keep_the_windows(agy):
    (agy / "credits.json").unlink()
    taken = quota.ag_reading()
    assert len(taken.windows) == 4 and taken.credits is None


def test_late_credits_keep_the_windows(agy, monkeypatch):
    monkeypatch.setattr(quota, "AG_QUOTA_TIMEOUT", 0.5)
    monkeypatch.setenv("AGY_CREDITS_DELAY", "5")
    started = time.monotonic()
    taken = quota.ag_reading()
    assert time.monotonic() - started < 3, "a late command must be killed at the deadline"
    assert len(taken.windows) == 4 and taken.credits is None


def test_failed_usage_is_a_failed_poll(agy):
    (agy / "usage.json").write_text(json.dumps({"status": "ERROR"}))
    assert quota.ag_reading() is None
    record = json.loads(quota.AG_CACHE.read_text())
    assert record["at"] is None and record["retry_at"] > time.time()


def test_failed_usage_does_not_wait_for_credits(agy, monkeypatch):
    (agy / "usage.json").write_text(json.dumps({"status": "ERROR"}))
    monkeypatch.setenv("AGY_CREDITS_DELAY", "30")
    started = time.monotonic()
    assert quota.ag_reading() is None
    assert time.monotonic() - started < 2, "credits were awaited after usage failed"


def test_late_usage_is_a_failed_poll(agy, monkeypatch):
    monkeypatch.setattr(quota, "AG_QUOTA_TIMEOUT", 0.3)
    monkeypatch.setenv("AGY_USAGE_DELAY", "5")
    assert quota.ag_reading() is None


def test_without_agy_nothing_is_run_or_delayed(monkeypatch):
    monkeypatch.setattr(quota.shutil, "which", lambda name: None)
    monkeypatch.setattr(quota, "_ag_reported", lambda: pytest.fail("agy was run"))
    assert quota.ag_reading() is None
    assert not quota.AG_CACHE.exists(), "a missing agy is not a failure to back off from"


# ------------------------------------------------------ antigravity cache


@pytest.fixture
def ag_polled(monkeypatch):
    """Count agy polls and answer with the sample payload."""
    made = []
    payload = {
        "usage": quota._ag_data(AG_USAGE, "usage"),
        "credits": quota._ag_data(AG_CREDITS, "credits"),
    }

    def reported():
        made.append(len(made))
        return quota.Response(payload)

    monkeypatch.setattr(quota.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(quota, "_ag_reported", reported)
    return made


def test_credits_survive_the_cache_round_trip(ag_polled):
    taken = quota.ag_reading()
    assert quota._cached(quota.AG_CACHE) == (taken, 0.0, 0.0)
    assert quota.ag_shape() == taken


def test_fresh_antigravity_cache_skips_agy(ag_polled):
    quota.ag_reading()
    quota.ag_reading()
    assert ag_polled == [0]


def test_antigravity_failure_backs_off_and_keeps_the_reading(ag_polled, monkeypatch):
    taken = quota.ag_reading()
    record = json.loads(quota.AG_CACHE.read_text())
    quota.AG_CACHE.write_text(json.dumps({**record, "at": record["at"] - quota.QUOTA_TTL}))
    monkeypatch.setattr(quota, "_ag_reported", lambda: quota.Response())
    assert quota.ag_reading().windows == taken.windows
    assert json.loads(quota.AG_CACHE.read_text())["retry_at"] > time.time()


def test_the_sources_keep_separate_caches_and_claims(ag_polled, polled):
    quota.ag_reading()
    quota.quota_reading()
    assert ag_polled == [0] and polled == [0]
    assert quota.CACHE != quota.AG_CACHE
    assert quota._cached(quota.CACHE)[0].credits is None
    assert quota._cached(quota.AG_CACHE)[0].spend is None


def test_antigravity_claim_outlasts_its_longer_deadline(ag_polled, monkeypatch):
    lease = quota.AG_CACHE.with_suffix(".lease")
    lease.parent.mkdir(parents=True, exist_ok=True)
    lease.touch()
    stamp = time.time() - quota.QUOTA_TIMEOUT * 2 - 1  # expired for Claude, not for agy
    os.utime(lease, (stamp, stamp))
    assert quota.ag_reading() is None and ag_polled == []


def test_an_old_cache_without_credits_still_reads(monkeypatch):
    quota.AG_CACHE.parent.mkdir(parents=True, exist_ok=True)
    quota.AG_CACHE.write_text(json.dumps({"at": time.time(), "windows": [], "spend": None}))
    assert quota.ag_shape().credits is None
