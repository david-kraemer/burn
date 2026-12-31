"""Asking each agent's account for its quota: what is sent, and what each answer means."""

import io
import json
import os
import sys
import time
import urllib.error

import pytest

from burn.agents import AntigravityAccount, ClaudeAccount, QuotaUnavailable
from burn.model import Credits, Spend
from burn.text import iso_epoch


def script(path, text):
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
    """Stands in for urlopen: gives one answer, and keeps what it was sent."""

    def __init__(self):
        self.answer, self.tokens, self.timeout = json.dumps(PAYLOAD), [], None

    def __call__(self, request, timeout, context):
        self.tokens.append(request.headers["Authorization"].removeprefix("Bearer "))
        self.timeout = timeout
        if isinstance(self.answer, Exception):
            raise self.answer
        return io.BytesIO(self.answer.encode())


@pytest.fixture
def endpoint(monkeypatch):
    opened = Endpoint()
    monkeypatch.setattr("urllib.request.urlopen", opened)
    return opened


def credentials(token="sk-live", expires_in=3600):
    return json.dumps({"claudeAiOauth": {
        "accessToken": token, "expiresAt": (time.time() + expires_in) * 1000}})


@pytest.fixture(autouse=True)
def stores(monkeypatch, tmp_path):
    """Set what each credentials store holds: the keychain, the file, the named file."""
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.delenv("BURN_CLAUDE_CREDENTIALS", raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")

    def hold(keychain=None, file=None, named=None):
        (tmp_path / "item").write_text(keychain or "")
        script(tmp_path / "bin" / "security", f"cat '{tmp_path / 'item'}'")
        (tmp_path / "config").mkdir(exist_ok=True)
        (tmp_path / "config" / ".credentials.json").write_text(file or "")
        if named is not None:
            (tmp_path / "named").write_text(named)
            monkeypatch.setenv("BURN_CLAUDE_CREDENTIALS", str(tmp_path / "named"))

    hold(file=credentials())
    return hold


@pytest.fixture
def claude(endpoint):
    """The reading made from a report, or from the sample one."""

    def read(report=PAYLOAD):
        endpoint.answer = report if isinstance(report, Exception) else json.dumps(report)
        return ClaudeAccount().fetch()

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


@pytest.mark.parametrize("report", [{}, {"limits": None}, {"limits": ["nonsense", None]}])
def test_no_limits_yield_no_windows(claude, report):
    assert claude(report).windows == ()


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


@pytest.mark.parametrize("answer", [
    ["nonsense"], None, {"limits": [{"percent": "lots"}]}, {"limits": [{"scope": "Fable"}]},
    urllib.error.URLError("no route"), TimeoutError(),
])
def test_an_answer_that_makes_no_sense_or_never_comes_is_no_answer(claude, answer):
    with pytest.raises(QuotaUnavailable):
        claude(answer)


@pytest.mark.parametrize("header, wait", [("161", 161.0), (None, 0.0), ("soon", 0.0), ("-5", 0.0)])
def test_a_refusal_says_how_long_to_wait(claude, header, wait):
    body = io.BytesIO()
    with pytest.raises(QuotaUnavailable) as refused:
        claude(urllib.error.HTTPError("url", 429, "slow down", {"Retry-After": header}, body))
    assert refused.value.retry_after == wait
    assert body.closed, "the connection was left open"


def test_the_keychain_and_the_request_share_one_deadline(endpoint, stores, tmp_path):
    """Their sum would keep a one-shot command waiting."""
    script(tmp_path / "bin" / "security", f"sleep 0.3; echo '{credentials()}'")
    ClaudeAccount(timeout=2.0).fetch()
    assert 0 < endpoint.timeout < 1.7


def test_a_keychain_that_never_answers_is_no_answer(endpoint, tmp_path):
    """The file is not tried: no time is left for a request."""
    script(tmp_path / "bin" / "security", "exec sleep 30")
    with pytest.raises(QuotaUnavailable):
        ClaudeAccount(timeout=0.2).fetch()
    assert endpoint.tokens == []


# ----------------------------------------------------------- claude's credentials


@pytest.fixture
def token(endpoint):
    """The token a request is made with, or None if none is made."""

    def sent():
        try:
            ClaudeAccount().fetch()
        except QuotaUnavailable:
            assert endpoint.tokens == []
            return None
        return endpoint.tokens.pop()

    return sent


LIVE, OLD = credentials, lambda token: credentials(token, expires_in=-1)


@pytest.mark.parametrize("held, wanted", [
    ({"keychain": LIVE("item"), "file": LIVE("file")}, "item"),
    ({"keychain": OLD("item"), "file": LIVE("file")}, "file"),
    ({"keychain": "not json", "file": LIVE("file")}, "file"),
    ({"file": LIVE("file")}, "file"),
    ({"file": OLD("file")}, None),
    ({"keychain": LIVE("item"), "file": LIVE("file"), "named": LIVE("named")}, "named"),
    # Another store may hold another account. Do not report its quota instead.
    ({"keychain": LIVE("item"), "file": LIVE("file"), "named": OLD("named")}, None),
])
def test_the_first_store_with_a_live_token_wins(token, stores, held, wanted):
    stores(**held)
    assert token() == wanted


def test_other_systems_have_no_keychain(token, stores, monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    stores(keychain=credentials("item"), file=credentials("file"))
    assert token() == "file"


def test_the_file_is_in_the_home_directory_by_default(token, stores, monkeypatch, tmp_path):
    stores()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", "")
    monkeypatch.setenv("HOME", str(tmp_path))
    assert token() is None
    (tmp_path / ".claude").mkdir()
    (tmp_path / ".claude" / ".credentials.json").write_text(credentials("home"))
    assert token() == "home"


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
def test_a_malformed_file_gives_no_token(token, stores, document):
    stores(file=document)
    assert token() is None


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
    """A scripted ``agy``. It answers from files in the directory returned."""
    script(tmp_path / "bin" / "agy", ANSWERS)
    (tmp_path / "usage.json").write_text(json.dumps(AG_USAGE))
    (tmp_path / "credits.json").write_text(json.dumps(AG_CREDITS))
    monkeypatch.setenv("AGY_DIR", str(tmp_path))
    return tmp_path


def grouped(name, *buckets):
    """A usage answer with one group."""
    return json.dumps({"status": "SUCCESS", "command": {"data": {
        "groups": [{"name": name, "buckets": buckets}]}}})


def test_gemini_windows_come_first_then_by_duration(agy):
    taken = AntigravityAccount().fetch()
    assert [(w.scope, w.name, w.group) for w in taken.windows] == [
        ("Gemini", "5h", "session"), ("Gemini", "week", "weekly"),
        ("Claude/GPT", "5h", "session"), ("Claude/GPT", "week", "weekly"),
    ]
    assert taken.credits == Credits(remaining=1234) and taken.spend is None
    five, *_, unused = taken.windows
    assert five.used_percent == pytest.approx(1.96)
    assert five.resets_at == iso_epoch("2026-12-11T18:55:56Z")
    assert (unused.used_percent, unused.resets_at) == (0.0, None)


def test_malformed_groups_and_buckets_are_skipped(agy):
    answer = json.loads(grouped(
        "Gemini Models", "junk", {"window": "5h", "remaining_fraction": True},
        {"window": "5h", "remaining_fraction": 0.5},
    ))
    answer["command"]["data"]["groups"].append("junk")
    (agy / "usage.json").write_text(json.dumps(answer))
    assert [w.used_percent for w in AntigravityAccount().fetch().windows] == [50.0]


def test_unknown_names_are_kept_and_percentages_clamped(agy):
    (agy / "usage.json").write_text(grouped(
        "Future Models", {"window": "daily", "remaining_fraction": -0.2}, {"window": "5h"},
    ))
    (window,) = AntigravityAccount().fetch().windows
    assert (window.name, window.group, window.scope) == ("daily", "daily", "Future Models")
    assert window.used_percent == 100.0


@pytest.mark.parametrize("answer", [
    "", "null", json.dumps({**AG_USAGE, "status": "ERROR"}), '{"status": "SUCCESS"}',
    '{"status": "SUCCESS", "command": {"data": {}}}',
])
def test_without_usage_there_is_no_answer(agy, monkeypatch, answer):
    monkeypatch.setenv("AGY_CREDITS_DELAY", "30")
    (agy / "usage.json").write_text(answer)
    started = time.monotonic()
    with pytest.raises(QuotaUnavailable):
        AntigravityAccount().fetch()
    assert time.monotonic() - started < 3, "credits were awaited after usage failed"


@pytest.mark.parametrize("answer", [
    "", '{"status": "SUCCESS", "command": {"data": null}}',
    '{"status": "SUCCESS", "command": {"data": {"remaining_credits": true}}}',
])
def test_without_credits_only_the_balance_is_unknown(agy, answer):
    (agy / "credits.json").write_text(answer)
    taken = AntigravityAccount().fetch()
    assert len(taken.windows) == 4 and taken.credits is None


def test_both_commands_run_together_under_one_deadline(agy, monkeypatch):
    monkeypatch.setenv("AGY_USAGE_DELAY", "0.5")
    monkeypatch.setenv("AGY_CREDITS_DELAY", "30")
    started = time.monotonic()
    taken = AntigravityAccount(timeout=0.9).fetch()
    assert time.monotonic() - started < 1.3
    assert len(taken.windows) == 4 and taken.credits is None


def test_a_late_agy_is_killed_with_the_server_it_started(agy):
    script(agy / "bin" / "agy", 'sleep 30 & echo $! >> "$AGY_DIR/servers"; wait')
    with pytest.raises(QuotaUnavailable):
        AntigravityAccount(timeout=0.5).fetch()
    servers = [int(pid) for pid in (agy / "servers").read_text().split()]
    assert len(servers) == 2
    deadline = time.monotonic() + 5
    for server in servers:
        with pytest.raises(ProcessLookupError):
            while time.monotonic() < deadline:
                os.kill(server, 0)
                time.sleep(0.01)


def test_an_agy_that_cannot_start_is_no_answer(agy, monkeypatch):
    monkeypatch.setenv("PATH", str(agy / "bin"))  # Or the search goes on to a real one.
    (agy / "bin" / "agy").write_text("#!/no/such/shell")
    with pytest.raises(QuotaUnavailable):
        AntigravityAccount().fetch()


def test_without_agy_there_is_no_account(monkeypatch, tmp_path):
    monkeypatch.setenv("PATH", str(tmp_path))
    assert AntigravityAccount().fetch() is None
