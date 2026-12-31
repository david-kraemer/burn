"""Asking each agent's account for its quota: what is sent, and what each answer means."""

import http.server
import json
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from burn.agents import AntigravityAccount, ClaudeAccount, QuotaUnavailable
from burn.background import Cancelled
from burn.model import Credits, Spend
from burn.text import iso_epoch

URLOPEN = urllib.request.urlopen  # Before the offline fixture replaces it.


def fetched(account, cancel=None):
    return account.fetch(cancel or threading.Event())


def script(path, text):
    """An executable shell script, its directory first on the PATH."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\n{text}\n")
    path.chmod(0o755)


# --------------------------------------------------------------------- claude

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


class Endpoint:
    """A usage endpoint on this machine. It gives one answer and keeps what it was sent."""

    def __init__(self):
        self.body, self.status, self.headers, self.delay = json.dumps(PAYLOAD), 200, {}, 0.0
        self.tokens = []
        endpoint = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                endpoint.tokens.append(self.headers["Authorization"].removeprefix("Bearer "))
                time.sleep(endpoint.delay)
                self.send_response(endpoint.status)
                for name, value in endpoint.headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(endpoint.body.encode())

            def log_message(self, *args):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.handle_error = lambda *args: None  # A cancelled client hangs up.
        self.url = f"http://127.0.0.1:{self.server.server_port}/usage"

    def refuse(self, status, retry_after=None):
        self.status = status
        self.headers = {} if retry_after is None else {"Retry-After": retry_after}


@pytest.fixture
def endpoint(monkeypatch):
    serving = Endpoint()
    threading.Thread(target=serving.server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr("urllib.request.urlopen", URLOPEN)
    monkeypatch.setattr("burn.agents.claude.USAGE_URL", serving.url)
    yield serving
    serving.server.shutdown()
    serving.server.server_close()


def credentials(token="sk-live", **fields):
    fields = {"accessToken": token, "expiresAt": (time.time() + 3600) * 1000, **fields}
    return json.dumps({"claudeAiOauth": fields})


def expired(token):
    return credentials(token, expiresAt=(time.time() - 1) * 1000)


def stored(directory, document):
    """Write a credentials file as Claude Code names it."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".credentials.json"
    path.write_text(document)
    return path


@pytest.fixture(autouse=True)
def config(monkeypatch, tmp_path):
    """An empty config directory for Claude Code, on a system with no keychain."""
    monkeypatch.delenv("BURN_CLAUDE_CREDENTIALS", raising=False)
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(sys, "platform", "linux")
    return tmp_path / "config"


@pytest.fixture
def keychain(monkeypatch, tmp_path):
    """Set up a macOS keychain: what the ``security`` command does."""
    monkeypatch.setenv("PATH", f"{tmp_path / 'keychain'}:{os.environ['PATH']}")

    def holds(document=None, *, runs="exit 44"):
        monkeypatch.setattr(sys, "platform", "darwin")
        item = tmp_path / "keychain" / "item"
        script(item.with_name("security"), runs if document is None else f"cat '{item}'")
        item.write_text(document or "")

    return holds


@pytest.fixture
def token(endpoint):
    """The token a request is made with, or None if none is made."""

    def sent():
        endpoint.tokens.clear()
        try:
            fetched(ClaudeAccount())
        except QuotaUnavailable:
            assert endpoint.tokens == []
            return None
        return endpoint.tokens[0]

    return sent


@pytest.fixture
def claude(endpoint, config):
    """The reading made from a report, or from the sample one."""
    stored(config, credentials())

    def read(report=PAYLOAD):
        endpoint.body = json.dumps(report)
        return fetched(ClaudeAccount())

    return read


def test_a_report_becomes_windows_shortest_first(claude):
    windows = claude().windows
    assert [(w.name, w.scope, w.used_percent, w.active) for w in windows] == [
        ("5h", None, 2.0, False), ("week", None, 8.0, True), ("week", "Fable", 6.0, False),
    ]
    assert windows[0].resets_at == pytest.approx(1789512599.0)


def test_an_unknown_window_keeps_its_name_and_comes_last(claude):
    lunar = {"kind": "lunar", "group": "lunar", "percent": 3}
    windows = claude({"limits": [lunar, *PAYLOAD["limits"]]}).windows
    assert [w.name for w in windows] == ["5h", "week", "week", "lunar"]


def test_malformed_limits_yield_no_windows(claude):
    assert claude({}).windows == ()
    assert claude({"limits": ["nonsense", None]}).windows == ()


@pytest.mark.parametrize("limits", [None, []])
def test_no_limits_yield_no_windows(claude, limits):
    assert claude({"limits": limits}).windows == ()


@pytest.mark.parametrize("limits", [
    5, [{"percent": "lots"}], [{"percent": [1]}], [{"percent": 1, "scope": "Fable"}],
    [{"percent": 1, "scope": {"model": "Fable"}}],
])
def test_a_report_that_makes_no_sense_is_no_answer(claude, limits):
    with pytest.raises(QuotaUnavailable):
        claude({"limits": limits})


def test_extra_usage_is_in_major_currency_units(claude):
    assert claude().spend == Spend(used=261.32, cap=750.0)


@pytest.mark.parametrize("spend", [
    None, {**PAYLOAD["spend"], "enabled": False}, {"enabled": True},
    {"enabled": True, "used": 5, "limit": 10},
])
def test_disabled_or_malformed_extra_usage_is_left_out(claude, spend):
    assert claude({**PAYLOAD, "spend": spend}).spend is None


def test_a_zero_cap_gives_zero_percent():
    assert Spend(used=5.0, cap=0.0).used_percent == 0.0


def test_a_reading_is_as_old_as_its_answer_not_its_request(claude, endpoint):
    endpoint.delay = 0.3
    asked = time.time()
    assert claude().at >= asked + 0.3


# ------------------------------------------------------------ claude's refusals


@pytest.mark.parametrize("status, header, wait", [
    (429, "161", 161.0), (500, "600", 600.0), (401, "30", 30.0),
    (429, None, 0.0), (429, "soon", 0.0), (429, "-5", 0.0),
])
def test_any_refusal_says_how_long_to_wait(claude, endpoint, status, header, wait):
    endpoint.refuse(status, header)
    with pytest.raises(QuotaUnavailable) as refused:
        claude()
    assert refused.value.retry_after == wait
    assert refused.value.__cause__.fp.closed, "the connection was left open"


@pytest.mark.parametrize("body", ["not json", '["nonsense"]', '"nonsense"', "null", ""])
def test_an_answer_that_is_not_an_object_is_no_answer(claude, endpoint, body):
    claude()
    endpoint.body = body
    with pytest.raises(QuotaUnavailable):
        fetched(ClaudeAccount())


def test_an_unreachable_endpoint_is_no_answer(claude, monkeypatch):
    def unreachable(*args, **kwargs):
        raise urllib.error.URLError("no route")

    monkeypatch.setattr("urllib.request.urlopen", unreachable)
    with pytest.raises(QuotaUnavailable):
        claude()


# ------------------------------------------------------- claude's time and cancel


def test_a_late_answer_is_given_up_at_the_deadline(claude, endpoint):
    endpoint.delay = 3.0
    started = time.monotonic()
    with pytest.raises(QuotaUnavailable):
        fetched(ClaudeAccount(timeout=0.3))
    assert time.monotonic() - started < 1.5


def test_the_keychain_and_the_request_share_one_deadline(endpoint, keychain):
    """Their sum would keep a one-shot command waiting."""
    keychain(runs=f"sleep 0.5; echo '{credentials()}'")
    endpoint.delay = 3.0
    started = time.monotonic()
    with pytest.raises(QuotaUnavailable):
        fetched(ClaudeAccount(timeout=1.0))
    assert endpoint.tokens == ["sk-live"]
    assert time.monotonic() - started < 1.4, "the request must not restart the deadline"


def test_a_keychain_that_takes_all_the_time_leaves_none_for_a_request(endpoint, keychain, config):
    keychain(runs="sleep 30")
    stored(config, credentials())
    with pytest.raises(QuotaUnavailable):
        fetched(ClaudeAccount(timeout=0.2))
    assert endpoint.tokens == []


def assert_ends_when_cancelled(account):
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    started = time.monotonic()
    with pytest.raises(Exception):  # noqa: B017  Which one is the account's business.
        fetched(account, cancel)
    assert 0.25 < time.monotonic() - started < 1.5


@pytest.fixture
def cancelled():
    cancel = threading.Event()
    cancel.set()
    return cancel


@pytest.mark.parametrize("account", [ClaudeAccount(), AntigravityAccount()],
                         ids=["claude", "antigravity"])
def test_once_cancelled_no_command_is_run(agy, keychain, cancelled, monkeypatch, account):
    keychain(credentials())
    monkeypatch.setattr("subprocess.Popen", lambda *args, **kwargs: pytest.fail("started"))
    with pytest.raises(Cancelled):
        fetched(account, cancelled)


def test_a_cancel_during_the_lookup_sends_no_request(endpoint, config, monkeypatch):
    """The lookup may finish all the same, and find a token."""
    cancel = threading.Event()
    path = stored(config, credentials())
    monkeypatch.setenv("BURN_CLAUDE_CREDENTIALS", str(path))
    read_text = pathlib.Path.read_text

    def interrupted(*args, **kwargs):
        cancel.set()
        return read_text(*args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", interrupted)
    with pytest.raises(Cancelled):
        fetched(ClaudeAccount(), cancel)
    time.sleep(0.1)  # It would be sent from another thread.
    assert endpoint.tokens == []


def test_cancelling_ends_a_blocked_request(claude, endpoint):
    endpoint.delay = 3.0
    assert_ends_when_cancelled(ClaudeAccount())
    assert endpoint.tokens == ["sk-live"]


def test_cancelling_ends_the_keychain_lookup_and_sends_nothing(endpoint, keychain, config):
    keychain(runs="sleep 30")
    stored(config, credentials())
    assert_ends_when_cancelled(ClaudeAccount())
    assert endpoint.tokens == []


# ----------------------------------------------------------- claude's credentials


def test_the_credentials_file_is_read_where_there_is_no_keychain(token, config):
    stored(config, credentials("sk-file"))
    assert token() == "sk-file"


@pytest.mark.parametrize("unset", [None, ""])
def test_the_file_is_in_the_home_directory_without_a_config_dir(
    token, monkeypatch, tmp_path, unset
):
    if unset is None:
        monkeypatch.delenv("CLAUDE_CONFIG_DIR")
    else:
        monkeypatch.setenv("CLAUDE_CONFIG_DIR", unset)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    stored(tmp_path / "home" / ".claude", credentials("sk-home"))
    assert token() == "sk-home"


@pytest.mark.parametrize("variable, name", [
    ("CLAUDE_CONFIG_DIR", "~/other"),
    ("BURN_CLAUDE_CREDENTIALS", "~/other/.credentials.json"),
])
def test_a_tilde_in_either_variable_is_the_home_directory(
    token, monkeypatch, tmp_path, variable, name
):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv(variable, name)
    stored(tmp_path / "other", credentials("sk-other"))
    assert token() == "sk-other"
    monkeypatch.setenv(variable, "~no-such-user/x")
    assert token() is None


def test_a_live_keychain_token_wins_over_the_file(token, keychain, config):
    keychain(credentials("sk-keychain"))
    stored(config, credentials("sk-file"))
    assert token() == "sk-keychain"


@pytest.mark.parametrize("item", [
    None, "not json", json.dumps({"other": {}}), expired("sk-old"),
], ids=["absent", "malformed", "other", "expired"])
def test_an_unusable_keychain_item_falls_through_to_the_file(token, keychain, config, item):
    keychain(item)
    assert token() is None
    stored(config, credentials("sk-file"))
    assert token() == "sk-file"


def test_a_missing_security_command_falls_through_to_the_file(
    token, monkeypatch, tmp_path, config
):
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    stored(config, credentials("sk-file"))
    assert token() == "sk-file"


def test_the_named_file_wins_over_every_store(token, monkeypatch, tmp_path, keychain, config):
    keychain(credentials("sk-keychain"))
    stored(config, credentials("sk-file"))
    named = stored(tmp_path / "named", credentials("sk-named"))
    monkeypatch.setenv("BURN_CLAUDE_CREDENTIALS", str(named))
    assert token() == "sk-named"


def test_an_unusable_named_file_does_not_fall_through(
    token, monkeypatch, tmp_path, keychain, config
):
    """Another store may hold another account. Do not report its quota instead."""
    keychain(credentials("sk-keychain"))
    stored(config, credentials("sk-file"))
    monkeypatch.setenv("BURN_CLAUDE_CREDENTIALS", str(tmp_path / "missing.json"))
    assert token() is None
    named = stored(tmp_path / "named", expired("sk-old"))
    monkeypatch.setenv("BURN_CLAUDE_CREDENTIALS", str(named))
    assert token() is None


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
def test_a_malformed_file_gives_no_token(token, config, document):
    stored(config, document)
    assert token() is None


def test_a_missing_or_undecodable_file_gives_no_token(token, config):
    assert token() is None
    stored(config, "").write_bytes(b"\xff\xfe\x00")
    assert token() is None


def test_an_expired_token_is_neither_used_nor_refreshed(token, config):
    """Claude Code replaces expired tokens in its own store. burn writes none."""
    path = stored(config, expired("sk-old"))
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert token() is None
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert list(config.iterdir()) == [path]


# ----------------------------------------------------------------- antigravity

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

ANSWERS = """
if [ "$1" = usage ]; then
    sleep "${AGY_USAGE_DELAY:-0}"; exec cat "$AGY_DIR/usage.json"
fi
sleep "${AGY_CREDITS_DELAY:-0}"; exec cat "$AGY_DIR/credits.json"
"""


@pytest.fixture
def agy(monkeypatch, tmp_path):
    """Put a scripted ``agy`` first on the PATH. It answers from files in its directory."""
    home = tmp_path / "agy"
    script(home / "agy", ANSWERS)
    (home / "usage.json").write_text(json.dumps(AG_USAGE))
    (home / "credits.json").write_text(json.dumps(AG_CREDITS))
    monkeypatch.setenv("PATH", f"{home}:{os.environ['PATH']}")
    monkeypatch.setenv("AGY_DIR", str(home))
    return home


@pytest.fixture
def antigravity(agy):
    """The reading made from the groups in a usage answer, or from the sample one."""

    def read(groups=AG_USAGE["command"]["data"]["groups"]):
        answer = {"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": groups}}}
        (agy / "usage.json").write_text(json.dumps(answer))
        return fetched(AntigravityAccount())

    return read


def test_gemini_windows_come_first_then_by_duration(antigravity):
    taken = antigravity()
    assert [(w.scope, w.name, w.group) for w in taken.windows] == [
        ("Gemini", "5h", "session"), ("Gemini", "week", "weekly"),
        ("Claude/GPT", "5h", "session"), ("Claude/GPT", "week", "weekly"),
    ]
    assert taken.credits == Credits(remaining=1234)
    assert taken.spend is None and not taken.pending
    assert taken.at == pytest.approx(time.time(), abs=5)


def test_the_remaining_fraction_becomes_used_percent(antigravity):
    five, week, *_, unused = antigravity().windows
    assert five.used_percent == pytest.approx(1.96)
    assert week.used_percent == pytest.approx(1.14)
    assert five.resets_at == iso_epoch("2026-12-11T18:55:56Z")
    assert (unused.used_percent, unused.resets_at) == (0.0, None)


def test_used_percent_is_clamped(antigravity):
    buckets = [{"window": "weekly", "remaining_fraction": 1.5},
               {"window": "5h", "remaining_fraction": -0.2}]
    windows = antigravity([{"name": "Gemini Models", "buckets": buckets}]).windows
    assert {w.name: w.used_percent for w in windows} == {"week": 0.0, "5h": 100.0}


def test_an_unknown_window_and_group_keep_their_names(antigravity):
    buckets = [{"window": "daily", "remaining_fraction": 0.5}]
    (window,) = antigravity([{"name": "Future Models", "buckets": buckets}]).windows
    assert (window.name, window.group, window.scope) == ("daily", "daily", "Future Models")


def test_malformed_buckets_are_skipped(antigravity):
    buckets = ["junk", {"window": "5h"}, {"window": "5h", "remaining_fraction": "most"},
               {"window": "5h", "remaining_fraction": True},
               {"window": "5h", "remaining_fraction": 0.5}]
    windows = antigravity([{"name": "Gemini Models", "buckets": buckets}, "junk"]).windows
    assert [w.used_percent for w in windows] == [50.0]


@pytest.mark.parametrize("answer", [
    None, [], "text", {"status": "ERROR", "command": AG_USAGE["command"]},
    {"status": "SUCCESS"}, {"status": "SUCCESS", "command": {"name": "usage"}},
    {"status": "SUCCESS", "command": {"name": "credits", "data": {"groups": []}}},
    {"status": "SUCCESS", "command": {"name": "usage", "data": {}}},
    {"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": "none"}}},
    {"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": [{"buckets": 5}]}}},
])
def test_without_usage_there_is_no_answer(agy, answer):
    (agy / "usage.json").write_text(json.dumps(answer))
    with pytest.raises(QuotaUnavailable):
        fetched(AntigravityAccount())


@pytest.mark.parametrize("data", [{}, {"remaining_credits": "lots"}, {"remaining_credits": None},
                                  {"remaining_credits": False}, None])
def test_malformed_credits_are_unknown(antigravity, agy, data):
    answer = {"status": "SUCCESS", "command": {"name": "credits", "data": data}}
    (agy / "credits.json").write_text(json.dumps(answer))
    taken = antigravity()
    assert len(taken.windows) == 4 and taken.credits is None


def test_a_failed_credits_command_keeps_the_windows(antigravity, agy):
    (agy / "credits.json").unlink()
    taken = antigravity()
    assert len(taken.windows) == 4 and taken.credits is None


def test_both_commands_run_together(antigravity, monkeypatch):
    monkeypatch.setenv("AGY_USAGE_DELAY", "0.6")
    monkeypatch.setenv("AGY_CREDITS_DELAY", "0.6")
    started = time.monotonic()
    assert antigravity().credits is not None
    assert time.monotonic() - started < 1.1, "the commands ran one after the other"


def test_late_credits_keep_the_windows(agy, monkeypatch):
    monkeypatch.setenv("AGY_CREDITS_DELAY", "30")
    started = time.monotonic()
    taken = fetched(AntigravityAccount(timeout=0.5))
    assert time.monotonic() - started < 3, "a late command must be killed at the deadline"
    assert len(taken.windows) == 4 and taken.credits is None


def test_late_usage_is_no_answer(agy, monkeypatch):
    monkeypatch.setenv("AGY_USAGE_DELAY", "30")
    with pytest.raises(QuotaUnavailable):
        fetched(AntigravityAccount(timeout=0.3))


def test_failed_usage_does_not_wait_for_credits(agy, monkeypatch):
    (agy / "usage.json").write_text(json.dumps({"status": "ERROR"}))
    monkeypatch.setenv("AGY_CREDITS_DELAY", "30")
    started = time.monotonic()
    with pytest.raises(QuotaUnavailable):
        fetched(AntigravityAccount())
    assert time.monotonic() - started < 2, "credits were awaited after usage failed"


@pytest.mark.parametrize("command", ["USAGE", "CREDITS"])
def test_cancelling_gives_no_reading_not_half_of_one(agy, monkeypatch, command):
    """A balance still on its way is not an unknown balance."""
    monkeypatch.setenv(f"AGY_{command}_DELAY", "30")
    assert_ends_when_cancelled(AntigravityAccount())


def test_without_agy_there_is_no_account(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert fetched(AntigravityAccount()) is None
