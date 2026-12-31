"""The programmatic interface: the snapshot document, once and as a stream."""

import asyncio
import importlib
import json
import pkgutil
import threading
import time

import pytest

import burn
from burn import (
    Credits,
    Query,
    Quota,
    Reading,
    Reconciliation,
    Snapshot,
    Source,
    Spend,
    Usage,
    ingest,
)

# The command and what it draws with: parts of the package that `import burn` leaves out.
PROGRAM = {"burn.__main__", "burn.cli", "burn.tui"}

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
    doc = burn.burn_document(reported, Query(window=60))
    assert doc.keys() >= DOCUMENT_KEYS
    assert doc["schema"] == 2
    assert list(doc["quotas"]) == ["cc", "cx", "ag"]
    assert all(entry.keys() >= READING_KEYS for entry in doc["quotas"].values())
    assert doc["quotas"]["cc"]["windows"][0].keys() >= QUOTA_KEYS
    assert doc["sessions"][0].keys() >= ROW_KEYS
    assert doc["window_minutes"] == 60


def test_each_agent_keeps_its_own_kind_of_credit(reported):
    quotas = burn.burn_document(reported, Query())["quotas"]
    assert quotas["cc"]["spend"] == {"used": 1.5, "cap": 10.0}
    assert quotas["cc"]["credits"] is None
    assert quotas["ag"]["credits"] == {"remaining": 40}
    assert quotas["ag"]["spend"] is None
    assert [w["scope"] for w in quotas["ag"]["windows"]] == ["Gemini", "Claude/GPT"]


def test_the_agent_filter_does_not_narrow_quota(reported):
    doc = burn.burn_document(reported, Query(source=Source.CODEX))
    assert list(doc["quotas"]) == ["cc", "cx", "ag"]


def test_the_document_survives_a_json_round_trip(reported):
    doc = burn.burn_document(reported, Query())
    assert json.loads(json.dumps(doc)) == doc


def test_reset_times_stay_raw_epochs(reported):
    doc = burn.burn_document(reported, Query())
    assert doc["quotas"]["cc"]["windows"][0]["resets_at"] == 1789797599.5
    assert doc["quotas"]["cx"]["windows"] == [{
        "name": "7d00h", "group": "weekly", "used_percent": 12.0, "resets_at": 1789797000,
        "scope": None, "active": False,
    }]
    assert doc["quotas"]["ag"]["windows"][1]["resets_at"] is None


def test_the_document_says_how_old_its_quota_is(reported):
    import dataclasses

    doc = burn.burn_document(reported, Query())
    assert (doc["quotas"]["cc"]["at"], doc["quotas"]["cc"]["pending"]) == (990.0, False)
    assert doc["quotas"]["cx"]["at"] == 980.0
    pending = dataclasses.replace(reported.quotas[Source.CLAUDE], pending=True)
    stale = dataclasses.replace(reported, quotas={**reported.quotas, Source.CLAUDE: pending})
    assert burn.burn_document(stale, Query())["quotas"]["cc"]["pending"] is True
    assert burn.burn_document(Snapshot(at=1.0), Query())["quotas"] == {}


def test_a_pending_document_keeps_its_windows_and_their_age(reported):
    """Consumers see the windows, that their values are withheld, and how old they are."""
    import dataclasses

    pending = dataclasses.replace(reported.quotas[Source.CLAUDE], pending=True)
    stale = dataclasses.replace(
        reported, at=990.0 + 3600, quotas={**reported.quotas, Source.CLAUDE: pending}
    )
    doc = burn.burn_document(stale, Query())
    assert doc["quotas"]["cc"]["pending"] is True
    assert [q["name"] for q in doc["quotas"]["cc"]["windows"]] == ["week"]
    assert doc["at"] - doc["quotas"]["cc"]["at"] == 3600


# ---------------------------------------------------------------------- query


def test_the_snapshot_document_gains_no_fields(reported):
    """The live contract is fixed at schema 2; reports carry their own fields."""
    doc = burn.burn_document(reported, Query(project="p", sessions=("aaa",)))
    assert doc.keys() == DOCUMENT_KEYS


def test_the_snapshot_document_lists_every_session_whatever_top_says(snapshot, call):
    crowded = snapshot(calls=[call(at=999.0, session=f"s{n:02d}") for n in range(40)])
    assert len(burn.burn_document(crowded, Query(top=3))["sessions"]) == 40


# ------------------------------------------------------------------- reports


@pytest.fixture
def worked(snapshot, call, tool):
    """Two related sessions and one of another agent, with growth, turns and cache writes."""
    return snapshot(
        at=10_000.0,
        calls=[
            call(at=9000.0, session="aaa1", project="p", prompt="first ask", thinking=3,
                 usage=Usage(10, 100, 0, 5), cache_5m=100),
            call(at=9050.0, session="aaa1", project="q", prompt="first ask", fanout=True,
                 usage=Usage(10, 900, 100, 5), cache_1h=900),
            call(at=9900.0, session="aaa1", project="p", prompt="second ask",
                 usage=Usage(10, 200, 0, 5), cache_5m=200),
            call(at=9910.0, session="aaa2", project="p", prompt="other", model="m2",
                 usage=Usage(10, 0, 30, 5)),
            call(at=9920.0, session="bbb1", project="spade", source="cx", model="gpt-5.6",
                 usage=Usage(50, 0, 50, 1)),
        ],
        tools=[tool(9020.0, "Bash", session="aaa1"),
               tool(9030.0, "Read", session="aaa1", size=50), tool(9915.0, "exec", session="bbb1")],
    )


HEADING = {"schema", "at", "window_minutes", "source", "project"}
REPORTS = {
    "tools": burn.burn_tools_document,
    "turns": burn.burn_turns_document,
    "session": lambda s, q: burn.burn_session_document(s, ["aaa"], q),
    "cost": burn.burn_cost_document,
    "waste": burn.burn_waste_document,
}


@pytest.mark.parametrize("build", REPORTS.values(), ids=REPORTS)
@pytest.mark.parametrize("empty", [False, True])
def test_every_report_describes_itself_and_is_plain_json(build, empty, worked):
    query = Query(window=60, source=Source.CLAUDE, project="p")
    doc = build(Snapshot(at=5.0) if empty else worked, query)
    assert doc.keys() >= HEADING | {"totals"}
    assert (doc["schema"], doc["at"]) == (2, 5.0 if empty else 10_000.0)
    assert (doc["window_minutes"], doc["source"], doc["project"]) == (60, "cc", "p")
    assert json.loads(json.dumps(doc)) == doc


def test_tools_totals_cover_the_tools_that_top_cut(worked):
    every = burn.burn_tools_document(worked, Query())
    cut = burn.burn_tools_document(worked, Query(top=1))
    assert len(cut["tools"]) == 1 < len(every["tools"]) == cut["totals"]["tools"]
    assert cut["totals"] == every["totals"]
    assert every["tools"][0].keys() == {"name", "added", "calls", "carried", "cost"}
    assert every["totals"]["carried"] == sum(t["carried"] for t in every["tools"])


def test_turns_carry_their_whole_prompt(snapshot, call):
    prompt = "word " * 100
    doc = burn.burn_turns_document(snapshot(calls=[call(at=999.0, prompt=prompt)]), Query())
    (turn,) = doc["turns"]
    assert turn.keys() == {
        "when", "source", "session", "project", "calls", "weight", "cost", "prompt",
    }
    assert turn["prompt"] == prompt and turn["when"] == 999.0


def test_session_reports_several_targets_and_the_ones_not_found(worked):
    doc = burn.burn_session_document(worked, ["aaa", "bbb1", "zzz"])
    assert doc["matched"] == {"aaa": ["aaa1", "aaa2"], "bbb1": ["bbb1"], "zzz": []}
    assert {s["session"] for s in doc["sessions"]} == {"aaa1", "aaa2", "bbb1"}
    weights = [s["weight"] for s in doc["sessions"]]
    assert weights == sorted(weights, reverse=True)
    totals = doc["totals"]
    assert (totals["sessions"], totals["calls"]) == (3, 5)
    assert totals["weight"] == pytest.approx(sum(weights))
    assert {m["model"] for m in totals["models"]} == {"claude-opus-5", "m2", "gpt-5.6"}


def test_session_describes_each_session(worked):
    (one,) = burn.burn_session_document(worked, "aaa1")["sessions"]
    assert (one["source"], one["projects"]) == ("cc", ["p", "q"])
    assert (one["ctx"], one["peak"], one["compactions"]) == (210, 1010, 1)
    assert (one["cache_write"], one["think"], one["fanout"]) == (1200, 3, True)
    assert one["cache"] == pytest.approx(100 * 100 / 1330)
    assert [t["name"] for t in one["tools"]] == ["Bash", "Read"]


def test_overlapping_targets_count_a_session_once(worked):
    doc = burn.burn_session_document(worked, ["aaa", "aaa1"])
    assert doc["matched"]["aaa1"] == ["aaa1"]
    assert doc["totals"]["sessions"] == len(doc["sessions"]) == 2


def test_session_targets_replace_the_querys_sessions(worked):
    doc = burn.burn_session_document(worked, "bbb", Query(sessions=("aaa",)))
    assert list(doc["matched"]) == ["bbb"]


@pytest.mark.parametrize("targets", [[], "", ["aaa", ""]])
def test_session_refuses_missing_or_blank_targets(targets, worked):
    with pytest.raises(ValueError):
        burn.burn_session_document(worked, targets)


def test_cost_lists_rates_and_spend(worked, monkeypatch):
    from burn import analysis, api

    for module in (analysis, api):
        monkeypatch.setattr(module, "rates_solved", lambda: {"m2": (2.0, 7)})
    doc = burn.burn_cost_document(worked, Query(top=1))
    assert doc["rates"] == [{"model": "m2", "dollars_per_weighted_mtok": 2.0, "samples": 7}]
    assert doc["totals"]["projects"] == 3 and len(doc["projects"]) == 1
    # m2 at its solved rate, claude-opus-5 at list price; gpt-5.6 names no listed model.
    opus = 30 * 5 + 15 * 25 + 300 * 6.25 + 900 * 10 + 100 * 0.5
    assert doc["totals"]["cost"] == pytest.approx((38 * 2.0 + opus) / 1e6)


def test_waste_splits_idle_from_churn(worked):
    doc = burn.burn_waste_document(worked, Query())
    totals = doc["totals"]
    assert (totals["idle_tokens"], totals["idle_events"], totals["churn_tokens"]) == (200, 1, 900)
    assert totals["premium_tokens"] == pytest.approx(200 * 1.15)
    assert doc["sessions"] == [{
        "session": "aaa1", "cache_write": 1200, "cache_5m": 300, "cache_1h": 900, "resumes": 1,
    }]


def test_a_project_filter_invents_no_idle_gap(worked):
    """Without the call made in q, aaa1's writes would all seem to follow one long gap."""
    whole = burn.burn_waste_document(worked, Query(sessions=("aaa1",)))["totals"]
    assert burn.burn_waste_document(worked, Query(project="p"))["totals"] == whole


def test_verify_lists_every_session_and_the_spread():
    found = [Reconciliation("a", 99.0, 100.0, False), Reconciliation("b", 40.0, 100.0, True)]
    doc = burn.burn_verify_document(found, at=7.0)
    assert doc == {
        "schema": 2, "at": 7.0,
        "summary": {"count": 2, "median": 60.0, "worst": 60.0},
        "sessions": [
            {"session": "b", "observed": 40.0, "billed": 100.0, "fanout": True, "unseen": 60.0},
            {"session": "a", "observed": 99.0, "billed": 100.0, "fanout": False, "unseen": 1.0},
        ],
    }
    empty = burn.burn_verify_document([], at=7.0)
    assert empty["summary"] == {"count": 0, "median": None, "worst": None}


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


def test_latest_filters_by_session_and_project(tree):
    path, _ = tree
    append(path, record("m1"), record("m2", session="99999999-8888-7777"))

    def sessions(**filters):
        doc = asyncio.run(burn.burn_latest(60, remote=False, **filters))
        return [row["session"] for row in doc["sessions"]]

    assert sessions(sessions=["99999999-8888-7777"]) == ["99999999-888"]
    assert len(sessions(project="proj")) == 2 and sessions(project="nosuch") == []


def test_reports_read_the_transcripts_and_never_ask_for_quota(tree, monkeypatch):
    path, _ = tree
    append(path, record("m1"))
    asked = []
    sample = ingest.Tailer.sample

    async def spied(self, window, settle=0.0):
        asked.append((window, self._remote, settle))
        return await sample(self, window, settle)

    monkeypatch.setattr(ingest.Tailer, "sample", spied)
    query = Query(window=60)
    for report in (burn.burn_tools, burn.burn_turns, burn.burn_cost, burn.burn_waste):
        assert asyncio.run(report(query))["window_minutes"] == 60
    doc = asyncio.run(burn.burn_session("11111111-2222-3333", query))
    assert doc["matched"] == {"11111111-2222-3333": ["11111111-222"]}
    assert asked == [(60, False, 0.0)] * 5
    assert asyncio.run(burn.burn_tools())["window_minutes"] == 300


def test_verify_reads_the_closed_sessions(monkeypatch):
    from burn import api

    monkeypatch.setattr(
        api, "transcripts_audit", lambda: [Reconciliation("a", 50.0, 100.0, False)]
    )
    assert asyncio.run(burn.burn_verify())["summary"]["count"] == 1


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


def exported(package):
    """Every name in the ``__all__`` of a package's submodules, which must each define one."""
    names = set()
    for info in pkgutil.iter_modules(package.__path__, f"{package.__name__}."):
        if info.name in PROGRAM:
            continue
        module = importlib.import_module(info.name)
        assert "__all__" in vars(module), f"{info.name} defines no __all__"
        names |= set(module.__all__)
    return names


def test_the_public_surface_is_the_top_level_namespace():
    names = exported(burn)
    assert all(getattr(burn, name) is not None for name in names)
    assert all(name.startswith("burn_") for name in names if name.islower())


def test_the_terminal_surface_is_its_own_namespace():
    from burn import tui

    names = exported(tui)
    assert names == {"View", "console_monitor", "render_report"}
    assert all(getattr(tui, name) is not None for name in names)
    assert not any(hasattr(burn, name) for name in names)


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


@pytest.mark.parametrize(
    "report",
    [
        burn.burn_tools,
        burn.burn_turns,
        burn.burn_cost,
        burn.burn_waste,
        lambda: burn.burn_session("any"),
    ],
    ids=["tools", "turns", "cost", "waste", "session"],
)
def test_reports_solve_rates_off_the_event_loop(solvers, report):
    asyncio.run(report())
    assert len(solvers) == 1 and solvers[0] is not threading.main_thread()


def test_documents_solve_rates_once_off_the_event_loop(solvers):
    async def run():
        stream = burn.burn_documents(interval=0.0, remote=False)
        docs = [await anext(stream) for _ in range(3)]
        await stream.aclose()
        return docs

    assert all(doc["sessions"][0]["cost"] > 0 for doc in asyncio.run(run()))
    assert len(solvers) == 1 and solvers[0] is not threading.main_thread()
