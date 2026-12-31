"""The programmatic interface: the snapshot document, once and as a stream."""

import asyncio
import json
import threading
import time

import pytest

import burn
from burn import Credits, Quota, Reading, Snapshot, Source, Spend, Usage, View, ingest

DOCUMENT_KEYS = {"schema", "at", "window_minutes", "source", "quotas", "sessions"}
READING_KEYS = {"at", "pending", "windows", "spend", "credits"}
QUOTA_KEYS = {"name", "group", "used_percent", "resets_at", "scope", "active"}
ROW_KEYS = {"session", "project", "weight", "rate", "cost", "ctx", "last"}


@pytest.fixture
def reported(snapshot, call):
    reading = Reading(
        at=990.0,
        windows=(Quota("week", "weekly", 8.0, resets_at=1789797599.5, active=True),),
        spend=Spend(used=1.5, cap=10.0),
    )
    codex = Reading(at=980.0, windows=(Quota("7d00h", "weekly", 12.0, 1789797000),))
    gemini = Reading(
        at=995.0,
        windows=(
            Quota("5h", "session", 2.0, resets_at=1789790000.0, scope="Gemini"),
            Quota("week", "weekly", 0.0, scope="Claude/GPT"),
        ),
        credits=Credits(remaining=40),
    )
    return snapshot(
        at=1000.0,
        calls=[call(at=950.0, session="aaa", usage=Usage(10, 20, 300, 40))],
        quotas={Source.CLAUDE: reading, Source.CODEX: codex, Source.ANTIGRAVITY: gemini},
    )


def test_the_document_has_every_schema_2_field(reported):
    doc = burn.burn_document(reported, View(window=60))
    assert doc.keys() >= DOCUMENT_KEYS
    assert doc["schema"] == 2
    assert list(doc["quotas"]) == ["cc", "cx", "ag"]
    assert all(entry.keys() >= READING_KEYS for entry in doc["quotas"].values())
    assert doc["quotas"]["cc"]["windows"][0].keys() >= QUOTA_KEYS
    assert doc["sessions"][0].keys() >= ROW_KEYS
    assert doc["window_minutes"] == 60


def test_each_agent_keeps_its_own_kind_of_credit(reported):
    quotas = burn.burn_document(reported, View())["quotas"]
    assert quotas["cc"]["spend"] == {"used": 1.5, "cap": 10.0}
    assert quotas["cc"]["credits"] is None
    assert quotas["ag"]["credits"] == {"remaining": 40}
    assert quotas["ag"]["spend"] is None
    assert [w["scope"] for w in quotas["ag"]["windows"]] == ["Gemini", "Claude/GPT"]


def test_the_agent_filter_does_not_narrow_quota(reported):
    doc = burn.burn_document(reported, View(source=Source.CODEX))
    assert list(doc["quotas"]) == ["cc", "cx", "ag"]


def test_the_document_survives_a_json_round_trip(reported):
    doc = burn.burn_document(reported, View())
    assert json.loads(json.dumps(doc)) == doc


def test_reset_times_stay_raw_epochs(reported):
    doc = burn.burn_document(reported, View())
    assert doc["quotas"]["cc"]["windows"][0]["resets_at"] == 1789797599.5
    assert doc["quotas"]["cx"]["windows"] == [{
        "name": "7d00h", "group": "weekly", "used_percent": 12.0, "resets_at": 1789797000,
        "scope": None, "active": False,
    }]
    assert doc["quotas"]["ag"]["windows"][1]["resets_at"] is None


def test_the_document_says_how_old_its_quota_is(reported):
    import dataclasses

    doc = burn.burn_document(reported, View())
    assert (doc["quotas"]["cc"]["at"], doc["quotas"]["cc"]["pending"]) == (990.0, False)
    assert doc["quotas"]["cx"]["at"] == 980.0
    pending = dataclasses.replace(reported.quotas[Source.CLAUDE], pending=True)
    stale = dataclasses.replace(reported, quotas={**reported.quotas, Source.CLAUDE: pending})
    assert burn.burn_document(stale, View())["quotas"]["cc"]["pending"] is True
    assert burn.burn_document(Snapshot(at=1.0), View())["quotas"] == {}


def test_a_pending_document_keeps_its_windows_and_their_age(reported):
    """Consumers see the windows, that their values are withheld, and how old they are."""
    import dataclasses

    pending = dataclasses.replace(reported.quotas[Source.CLAUDE], pending=True)
    stale = dataclasses.replace(
        reported, at=990.0 + 3600, quotas={**reported.quotas, Source.CLAUDE: pending}
    )
    doc = burn.burn_document(stale, View())
    assert doc["quotas"]["cc"]["pending"] is True
    assert [q["name"] for q in doc["quotas"]["cc"]["windows"]] == ["week"]
    assert doc["at"] - doc["quotas"]["cc"]["at"] == 3600


# ------------------------------------------------------------------ sampling


def record(message_id, session="11111111-2222-3333"):
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return {
        "type": "assistant", "timestamp": stamp, "sessionId": session, "cwd": "/x/proj",
        "requestId": "r", "message": {"id": message_id, "model": "claude-opus-5",
                                      "usage": {"input_tokens": 10}},
    }


@pytest.fixture
def tree(monkeypatch, tmp_path):
    """An empty Claude tree and a log of every (file, offset) the Tailer reads from."""
    root = tmp_path / "claude"
    monkeypatch.setattr(ingest, "TREES", ((root, Source.CLAUDE, "*/*.jsonl"),))
    reads = []
    tail = ingest._tail
    monkeypatch.setattr(
        ingest,
        "_tail",
        lambda path, offset: reads.append((path.name, offset)) or tail(path, offset),
    )
    path = root / "-proj" / "s.jsonl"
    path.parent.mkdir(parents=True)
    return path, reads


def append(path, *records):
    with path.open("a") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in records)


def test_latest_returns_one_document(tree):
    path, _ = tree
    append(path, record("m1"))
    doc = asyncio.run(burn.burn_latest(60, remote=False))
    assert [row["session"] for row in doc["sessions"]] == ["11111111-222"]


def test_documents_read_only_what_was_appended(tree):
    path, reads = tree
    append(path, record("m1"))

    async def run():
        found = []
        stream = burn.burn_documents(60, interval=0.01, remote=False)
        found.append(await anext(stream))
        append(path, record("m2", session="99999999-8888"))
        found.append(await anext(stream))
        await stream.aclose()
        return found

    first, second = asyncio.run(run())
    assert len(first["sessions"]) == 1
    assert len(second["sessions"]) == 2
    offsets = [offset for name, offset in reads if name == "s.jsonl"]
    assert offsets[0] == 0 and offsets[-1] > 0, "the second read must resume, not re-parse"


def test_documents_close_their_tailer_when_the_consumer_stops(tree, monkeypatch):
    closed = []
    monkeypatch.setattr(ingest.Tailer, "close", lambda self: closed.append(self))

    async def run():
        stream = burn.burn_documents(60, interval=0.01, remote=False)
        await anext(stream)
        await stream.aclose()

    asyncio.run(run())
    assert len(closed) == 1


def test_documents_wait_for_quota_only_on_the_first_sample(monkeypatch):
    waits = []

    async def sample(self, window, settle=0.0):
        waits.append(settle)
        return Snapshot(at=1.0)

    monkeypatch.setattr(ingest.Tailer, "sample", sample)

    async def run():
        stream = burn.burn_documents(60, interval=0.0)
        for _ in range(3):
            await anext(stream)
        await stream.aclose()

    asyncio.run(run())
    assert waits[0] > 0 and waits[1:] == [0.0, 0.0]


def test_the_public_surface_is_the_top_level_namespace():
    import importlib
    import pkgutil

    exported = set()
    for info in pkgutil.iter_modules(burn.__path__):
        if info.name.startswith("__"):
            continue
        module = importlib.import_module(f"burn.{info.name}")
        assert "__all__" in vars(module), f"burn.{info.name} defines no __all__"
        exported |= set(module.__all__)
    assert all(getattr(burn, name) is not None for name in exported)
    assert all(name.startswith("burn_") for name in exported if name.islower())


# --------------------------------------------------------------- billing rates


@pytest.fixture
def solvers(monkeypatch, reported):
    """Sample a fixed snapshot, and list the thread of each rate solve."""
    from burn import analysis, api

    async def sample(self, window, settle=0.0):
        return reported

    threads = []
    monkeypatch.setattr(api.Tailer, "sample", sample)
    monkeypatch.setattr(
        analysis, "_solve_rates",
        lambda: threads.append(threading.current_thread()) or {"claude-opus-5": (2.0, 1)},
    )
    return threads


def test_latest_solves_rates_off_the_event_loop(solvers):
    doc = asyncio.run(burn.burn_latest(remote=False))
    assert doc["sessions"][0]["cost"] > 0
    assert len(solvers) == 1 and solvers[0] is not threading.main_thread()


def test_documents_solve_rates_once_off_the_event_loop(solvers):
    async def run():
        stream = burn.burn_documents(interval=0.0, remote=False)
        docs = [await anext(stream) for _ in range(3)]
        await stream.aclose()
        return docs

    assert all(doc["sessions"][0]["cost"] > 0 for doc in asyncio.run(run()))
    assert len(solvers) == 1 and solvers[0] is not threading.main_thread()
