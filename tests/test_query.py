"""Selecting data with a Query, and the summaries both output forms share."""

import dataclasses

import pytest

from burn import Query, Reconciliation, Source, Usage
from burn.query import (
    SORT_FIELDS,
    calls_detail,
    calls_recreation,
    calls_rollup,
    calls_spend,
    calls_turns,
    query_rows,
    query_snapshot,
    query_whole,
    reconciliations_audit,
    targets_sessions,
)
from burn.tui.state import SORTS, View, view_rows


@pytest.fixture
def mixed(snapshot, call, tool):
    """Session aaa moves from project p to q and back; bbb is Codex; ccc is old."""
    return snapshot(
        at=10_000.0,
        calls=[
            call(at=100.0, session="ccc", project="p", usage=Usage(input=1)),
            call(at=9000.0, session="aaa", project="p", usage=Usage(input=100)),
            call(at=9100.0, session="aaa", project="q", usage=Usage(input=5000)),
            call(at=9200.0, session="aaa", project="p", usage=Usage(input=5100)),
            call(at=9300.0, session="bbb", project="q", source="cx", model="gpt-5.6",
                 usage=Usage(input=7)),
        ],
        tools=[tool(9050.0, "Read", session="aaa"), tool(9250.0, "exec", session="bbb")],
    )


def times(snapshot):
    return [c.at for c in snapshot.calls]


# ----------------------------------------------------------------- the record


def test_a_query_is_frozen_and_slotted():
    query = Query()
    with pytest.raises(dataclasses.FrozenInstanceError):
        query.window = 5
    assert not hasattr(query, "__dict__")


def test_query_defaults():
    assert dataclasses.asdict(Query()) == {
        "window": 300, "source": None, "sessions": (), "project": None, "needle": "",
        "sort": "weight", "reverse": True, "top": 15,
    }


def test_sessions_are_held_as_a_tuple():
    assert Query(sessions=["a", "b"]).sessions == ("a", "b")


def test_a_bare_string_of_sessions_is_refused():
    """It would iterate as one-letter prefixes and match unrelated sessions."""
    with pytest.raises(TypeError):
        Query(sessions="abc")


@pytest.mark.parametrize("blank", ["", "  "])
def test_a_blank_session_is_refused(blank):
    """An empty prefix matches everything: an unset shell variable must not."""
    with pytest.raises(ValueError):
        Query(sessions=("aaa", blank))


# ------------------------------------------------------------------- narrowing


def test_the_window_and_agent_narrow_the_snapshot(mixed):
    assert times(query_snapshot(Query(window=60), mixed)) == [9000.0, 9100.0, 9200.0, 9300.0]
    codex = query_snapshot(Query(window=60, source=Source.CODEX), mixed)
    assert times(codex) == [9300.0]
    assert [t.name for t in codex.tools] == ["exec"]


def test_sessions_match_by_any_prefix(mixed):
    assert times(query_snapshot(Query(sessions=("bb", "cc")), mixed)) == [100.0, 9300.0]
    assert query_snapshot(Query(sessions=("zzz",)), mixed).calls == ()


def test_targets_report_what_each_one_found(mixed):
    assert targets_sessions(["a", "bbb", "zz"], mixed.calls) == {
        "a": ["aaa"], "bbb": ["bbb"], "zz": [],
    }


def test_a_project_is_matched_exactly(mixed):
    assert times(query_snapshot(Query(window=60, project="p"), mixed)) == [9000.0, 9200.0]
    assert query_snapshot(Query(project="P"), mixed).calls == ()


def test_the_needle_narrows_calls_as_it_narrows_the_table(mixed):
    query = Query(needle="GPT")
    assert times(query_snapshot(query, mixed)) == [9300.0]
    assert [row.session for row in query_rows(query, mixed)] == ["bbb"]


def test_whole_sessions_keep_the_calls_made_in_other_projects(mixed):
    """Growth and idle gaps compare neighbours, so a project filter must not remove any."""
    whole = query_whole(Query(window=60, project="p"), mixed)
    assert times(whole) == [9000.0, 9100.0, 9200.0]
    assert [t.name for t in whole.tools] == ["Read"]


@pytest.mark.parametrize("narrow", [query_snapshot, query_whole])
def test_an_unfiltered_query_only_applies_the_window(narrow, mixed):
    assert narrow(Query(window=60), mixed) == mixed.since(3600)


# ---------------------------------------------------------------- View to Query


def test_a_view_carries_its_query():
    view = View(window=60, source=Source.CODEX, needle="x", sort="ctx", reverse=False,
                selected="k", zoomed=True, paused=True, limit=4e7)
    assert view.query == Query(
        window=60, source=Source.CODEX, needle="x", sort="ctx", reverse=False
    )


@pytest.mark.parametrize("view", [
    View(), View(window=60, sort="session", reverse=False), View(source=Source.CODEX),
    View(needle="q"),
])
def test_view_rows_are_the_rows_of_its_query(view, mixed):
    assert view_rows(view, mixed) == query_rows(view.query, mixed)


def test_the_screen_sorts_by_the_fields_the_command_line_offers():
    assert tuple(field for field, _ in SORTS) == SORT_FIELDS


@pytest.mark.parametrize("field", SORT_FIELDS)
def test_every_sort_field_orders_the_session_table(field, mixed):
    values = [getattr(row, field) for row in query_rows(Query(sort=field), mixed)]
    known = [value for value in values if value is not None]
    assert values == sorted(known, reverse=True) + [None] * (len(values) - len(known))


@pytest.mark.parametrize(("reverse", "expected"), [
    (True, ["dear", "cheap", "heavy", "light"]), (False, ["cheap", "dear", "light", "heavy"]),
])
def test_unknown_costs_sort_last_either_way(snapshot, call, priced, reverse, expected):
    calls = [call(session=name, model=model, usage=Usage(input=size)) for name, model, size in (
        ("light", "free", 10), ("cheap", "cheap", 30), ("heavy", "free", 20), ("dear", "dear", 30))]
    rows = query_rows(Query(sort="cost", reverse=reverse), snapshot(calls=calls))
    assert [row.session for row in rows] == expected


def test_top_does_not_cut_the_session_table(mixed):
    assert len(query_rows(Query(top=1), mixed)) == 4


# ------------------------------------------------------------------- summaries


@pytest.fixture
def priced(monkeypatch):
    from burn import analysis

    monkeypatch.setattr(analysis, "rates_solved", lambda: {"dear": (10.0, 1), "cheap": (1.0, 1)})


def test_turns_rank_by_cost_then_weight(call, priced):
    calls = [
        call(at=1.0, model="cheap", prompt="cheap", usage=Usage(input=2_000_000)),
        call(at=2.0, model="dear", prompt="dear", usage=Usage(input=1_000_000)),
        call(at=3.0, model="free", prompt="light", usage=Usage(input=10)),
        call(at=4.0, model="free", prompt="heavy", usage=Usage(input=20)),
        call(at=5.0, model="dear", prompt=""),
    ]
    turns = calls_turns(calls)
    assert [t.prompt for t in turns] == ["dear", "cheap", "heavy", "light"]
    assert (turns[0].cost, turns[0].when, turns[0].calls) == (10.0, 2.0, 1)
    assert [t.cost for t in turns[2:]] == [None, None]


def test_spend_is_grouped_by_agent_and_project(mixed):
    assert [(s.source, s.project, s.calls) for s in calls_spend(mixed.calls)] == [
        ("cc", "p", 3), ("cc", "q", 1), ("cx", "q", 1),
    ]


def test_detail_takes_context_from_the_main_thread(call):
    detail = calls_detail([
        call(at=1.0, project="p", model="a", usage=Usage(input=1000)),
        call(at=2.0, project="q", model="b", usage=Usage(input=9000), sidechain=True),
        call(at=3.0, project="p", model="a", usage=Usage(input=100, cache_read=300), thinking=5),
    ])
    assert (detail.ctx, detail.peak, detail.compactions) == (400, 1000, 1)
    assert detail.projects == ("p", "q")
    assert (detail.usage.calls, detail.usage.first, detail.usage.last) == (3, 1.0, 3.0)
    assert [(m.model, m.calls) for m in detail.usage.models] == [("b", 1), ("a", 2)]
    assert detail.usage.think == 5


def test_a_rollup_weighs_one_hour_writes_as_its_calls_do(call):
    calls = [call(usage=Usage(cache_write=100), cache_1h=100), call(usage=Usage(input=5))]
    rollup = calls_rollup(calls)
    assert rollup.weight == sum(m.weight for m in rollup.models) == 205


def test_a_rollup_of_nothing_is_zero():
    rollup = calls_rollup([])
    assert (rollup.calls, rollup.weight, rollup.cache, rollup.models) == (0, 0.0, 0.0, ())
    assert rollup.first is None and rollup.last is None


def test_recreation_separates_idle_from_churn_and_ranks_sessions(call):
    write = Usage(cache_write=100)
    report = calls_recreation([
        call(at=0.0, session="a", usage=write, cache_5m=100),
        call(at=10.0, session="a", usage=write, cache_1h=100),
        call(at=1000.0, session="a", usage=write, cache_1h=100),
        call(at=0.0, session="b", usage=Usage(cache_write=900), cache_5m=900),
        call(at=0.0, session="none", usage=Usage(input=5)),
    ])
    assert (report.waste.idle_tokens, report.waste.churn_tokens) == (100, 100)
    assert [(s.session, s.resumes) for s in report.sessions] == [("b", 0), ("a", 1)]
    assert (report.sessions[1].cache_5m, report.sessions[1].cache_1h) == (100, 200)


def test_an_audit_ranks_by_the_size_of_the_gap():
    found = [
        Reconciliation("small", 95.0, 100.0, False),
        Reconciliation("over", 180.0, 100.0, False),
        Reconciliation("under", 50.0, 100.0, True),
    ]
    audit = reconciliations_audit(found)
    assert [e.session for e in audit.entries] == ["over", "under", "small"]
    assert (audit.median, audit.worst) == (5.0, -80.0)


def test_an_empty_audit_has_no_statistics():
    audit = reconciliations_audit([])
    assert (audit.entries, audit.median, audit.worst) == ((), None, None)
