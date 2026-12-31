import json

import pytest

from burn.model import Call, Reading, Snapshot, Source, Tooling, Usage


@pytest.fixture
def call():
    """A Call factory. Every field defaults except the one under test."""

    def make(at=0.0, session="s1", *, source="cc", project="p", model="claude-opus-5",
             usage=None, **kwargs):
        return Call(at=at, source=source, session=session, project=project, model=model,
                    usage=usage or Usage(), **kwargs)

    return make


@pytest.fixture
def snapshot(call):
    """A Snapshot factory. ``reading`` is Claude's quota data; ``codex`` is a
    list of Codex windows, read at ``at``. Both add to ``quotas``."""

    def make(calls=(), tools=(), at=1000.0, quotas=None, *, reading=None, codex=()):
        held = dict(quotas or {})
        if reading is not None:
            held[Source.CLAUDE] = reading
        if codex:
            held[Source.CODEX] = Reading(at=at, windows=tuple(codex))
        ordered = {source: held[source] for source in Source if source in held}
        return Snapshot(at=at, calls=tuple(calls), tools=tuple(tools), quotas=ordered)

    return make


@pytest.fixture
def tool():
    def make(at, name, session="s1", size=100):
        return Tooling(at=at, session=session, name=name, size=size)

    return make


@pytest.fixture
def jsonl():
    """Render records as the transcript lines a parser reads."""
    return lambda *records: [json.dumps(r) for r in records]


@pytest.fixture(autouse=True)
def free_rates(monkeypatch, tmp_path):
    """Keep every test off the real billing cache and the real transcript tree."""
    from burn import analysis

    # Restored on teardown, so no test's rates reach the next.
    monkeypatch.setattr(analysis, "_solved", None)
    monkeypatch.setattr(analysis, "RATES_CACHE", tmp_path / "rates.json")
    monkeypatch.setattr(analysis, "CLAUDE_ROOT", tmp_path / "empty")


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    """Prevent tests from accessing the usage endpoint, ``agy``, or a quota cache.

    Stub ``_reported`` and ``_ag_reported``, not ``_token`` or ``_spawned``.
    Their tests stub the subprocess.
    """
    from burn import quota

    monkeypatch.setattr(quota, "_reported", lambda: quota.Response())
    monkeypatch.setattr(quota, "_ag_reported", lambda: quota.Response())
    monkeypatch.setattr(quota, "CACHE", tmp_path / "quota.json")
    monkeypatch.setattr(quota, "AG_CACHE", tmp_path / "quota-ag.json")
