"""Attribution, quota blocks, cache waste, and the billing cache."""

import concurrent.futures
import json
import threading
import time

import pytest

from burn import analysis
from burn.analysis import (
    PROMPT,
    _cached_rates,
    _save_rates,
    call_cost,
    calls_attribution,
    calls_block,
    calls_cost,
    calls_lanes,
    calls_resumes,
    calls_waste,
    costs_total,
    snapshot_table,
)
from burn.model import BLOCK, CostSource, Snapshot, Source, Usage


def growing(call, prefixes, session="s1", start=0.0, step=10.0, output=0):
    """A session whose context grows through the given prefixes."""
    return [
        call(at=start + i * step, session=session, usage=Usage(cache_read=p, output=output))
        for i, p in enumerate(prefixes)
    ]


# ----------------------------------------------------------------- attribution


def test_growth_with_no_tool_between_is_charged_to_the_prompt(call):
    blamed = calls_attribution(growing(call, [100, 300]), [])
    assert [(b.name, b.added) for b in blamed] == [(PROMPT, 200)]


def test_growth_is_split_in_proportion_to_result_size(call, tool):
    calls = growing(call, [0, 300])
    tools = [tool(5, "Read", size=200), tool(6, "Grep", size=100)]
    added = {b.name: b.added for b in calls_attribution(calls, tools)}
    assert added == {"Read": 200.0, "Grep": 100.0}


def test_the_assistants_own_output_is_not_blamed_on_a_tool(call, tool):
    # Growth is what entered the conversation, less what the model itself wrote.
    calls = growing(call, [0, 300], output=100)
    added = {b.name: b.added for b in calls_attribution(calls, [tool(5, "Read")])}
    assert added == {"Read": 200.0}


def test_tools_tied_exactly_on_the_step_boundary_all_get_credit(call, tool):
    # Three results landing on the same timestamp as the call that read them
    # must each be credited, not collapsed onto whichever sorts first.
    calls = growing(call, [0, 100, 200], step=10)
    tools = [tool(10.0, name) for name in ("Read", "Grep", "Glob")]
    added = {b.name: b.added for b in calls_attribution(calls, tools)}
    assert {"Read", "Grep", "Glob"} <= added.keys()
    assert sum(added[n] for n in ("Read", "Grep", "Glob")) == 100
    # The second step ran no tools at all, so its growth is the prompt's.
    assert added[PROMPT] == 100


def test_carried_exceeds_added_because_the_prefix_is_re_read(call, tool):
    calls = growing(call, [0, 100, 100, 100, 100])
    (blame,) = calls_attribution(calls, [tool(5, "Read")])
    assert blame.added == 100
    # Written once at 1.25, then re-read by each of the three later calls at 0.1.
    assert blame.carried == 100 * (1.25 + 0.1 * 3)


def test_attribution_does_not_bill_a_compaction_as_fresh_growth(call, tool):
    # The jump back up to 400 is a separate thread, not 300 tokens of new input.
    calls = growing(call, [100, 400, 110, 420])
    added = sum(b.added for b in calls_attribution(calls, [tool(5, "Read")]))
    assert added == 320  # 300 in one strand, 20 in the other


def test_attribution_is_empty_without_growth(call):
    assert calls_attribution(growing(call, [100, 100]), []) == []


# ------------------------------------------------------------------- the block


def test_no_block_when_the_last_one_has_closed(call):
    assert calls_block([call(at=0.0)], now=BLOCK + 1) is None


def test_a_block_starts_on_the_hour_of_its_first_request(call):
    start = calls_block([call(at=7200 + 130)], now=7200 + 200)
    assert start == 7200



def test_five_idle_hours_open_a_new_block(call):
    calls = [call(at=3600.0), call(at=3600.0 + 2 * BLOCK + 5)]
    assert calls_block(calls, now=3600.0 + 2 * BLOCK + 10) == 3600.0 + 2 * BLOCK


def test_no_calls_means_no_block():
    assert calls_block([], now=100.0) is None


# -------------------------------------------------------------------- the table


def test_a_row_summarises_one_session(call):
    calls = [
        call(at=0.0, usage=Usage(cache_write=100, cache_read=900), thinking=5),
        call(at=10.0, usage=Usage(cache_write=0, cache_read=1000), thinking=7),
    ]
    (row,) = snapshot_table(Snapshot(at=10.0, calls=tuple(calls)))
    assert row.calls == 2
    assert row.think == 12
    assert row.ctx == 1000  # the latest prefix, not the sum
    assert round(row.cache) == 95


def test_the_filter_matches_session_project_model_and_agent(snapshot, call):
    calls = [call(session="aaa", project="burn"), call(session="bbb", project="spade")]
    assert len(snapshot_table(snapshot(calls=calls), "spade")) == 1
    assert len(snapshot_table(snapshot(calls=calls), "OPUS")) == 2
    assert snapshot_table(snapshot(calls=calls), "nothing") == []


def test_lanes_bucket_each_agent_separately(call):
    calls = [
        call(at=95.0, source="cc", usage=Usage(input=10)),
        call(at=99.0, source="cx", usage=Usage(input=20)),
    ]
    series = calls_lanes(calls, now=100.0, seconds=10.0, width=10)
    assert series["cc"][5] == 10
    assert series["cx"][9] == 20


# ------------------------------------------------------------------- cache waste


def test_only_a_gap_longer_than_the_cache_life_counts_as_idle(call):
    calls = [
        call(at=0.0, usage=Usage(cache_read=10)),
        call(at=60.0, usage=Usage(cache_write=100)),   # in flow
        call(at=1000.0, usage=Usage(cache_write=500)),  # after a long gap
    ]
    summary = calls_waste(calls, ttl=300)
    assert (summary.idle_tokens, summary.idle_events, summary.churn_tokens) == (500, 1, 100)
    assert summary.premium == 500 * (1.25 - 0.1)
    assert calls_resumes(calls, ttl=300) == 1


def test_no_cache_creation_means_no_waste(call):
    assert calls_waste([call(at=0.0), call(at=9999.0)], ttl=300).total == 0


# ----------------------------------------------------------------------- rates


def test_a_corrupt_rates_cache_is_ignored_not_fatal():
    analysis.RATES_CACHE.parent.mkdir(parents=True, exist_ok=True)
    analysis.RATES_CACHE.write_text("{not json at all")
    assert _cached_rates() is None


def test_a_well_formed_but_wrongly_shaped_cache_is_ignored():
    analysis.RATES_CACHE.parent.mkdir(parents=True, exist_ok=True)
    analysis.RATES_CACHE.write_text(json.dumps({"model": "not a pair"}))
    assert _cached_rates() is None


def test_rates_round_trip_through_the_cache():
    _save_rates({"claude-opus-5": (5.35, 61)})
    assert _cached_rates() == {"claude-opus-5": (5.35, 61)}


def test_an_unwritable_cache_directory_is_survivable(monkeypatch, tmp_path):
    monkeypatch.setattr(analysis, "RATES_CACHE", tmp_path / "nope" / "x" / "rates.json")
    (tmp_path / "nope").write_text("i am a file, not a directory")
    _save_rates({"m": (1.0, 1)})  # must not raise
    assert _cached_rates() is None


def test_rates_are_solved_once_and_memoised(monkeypatch):
    calls = []
    monkeypatch.setattr(analysis, "_cached_rates", lambda: calls.append(1) or {"m": (2.0, 1)})
    assert analysis.rates_solved() == {"m": (2.0, 1)}
    assert analysis.rates_solved() == {"m": (2.0, 1)}
    assert len(calls) == 1


def test_concurrent_misses_solve_rates_once(monkeypatch):
    calls = []
    monkeypatch.setattr(
        analysis, "_cached_rates", lambda: calls.append(1) or time.sleep(0.05) or {"m": (2.0, 1)}
    )
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        for solving in [pool.submit(analysis.rates_warm) for _ in range(8)]:
            solving.result()
    assert len(calls) == 1
    assert analysis.rates_solved() == {"m": (2.0, 1)}


def test_a_new_epoch_keeps_the_old_rates_until_warmed(monkeypatch):
    """A frame drawn as the epoch turns must not wait for the scan."""
    answers = [{"m": (1.0, 1)}, {"m": (2.0, 1)}]
    monkeypatch.setattr(analysis, "_cached_rates", lambda: answers.pop(0))
    analysis.rates_warm()
    now = time.time()
    monkeypatch.setattr(analysis.time, "time", lambda: now + analysis.RATES_TTL)
    assert analysis.rates_solved() == {"m": (1.0, 1)}
    analysis.rates_warm()
    assert analysis.rates_solved() == {"m": (2.0, 1)}


def test_rates_in_use_stay_readable_while_the_next_epoch_is_solved(monkeypatch):
    started, release = threading.Event(), threading.Event()
    monkeypatch.setattr(analysis, "_cached_rates", lambda: {"m": (1.0, 1)})
    analysis.rates_warm()

    def slow():
        started.set()
        release.wait(5)
        return {"m": (2.0, 1)}

    monkeypatch.setattr(analysis, "_cached_rates", slow)
    now = time.time()
    monkeypatch.setattr(analysis.time, "time", lambda: now + analysis.RATES_TTL)
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        solving = pool.submit(analysis.rates_warm)
        assert started.wait(5)
        during = analysis.rates_solved()
        assert not solving.done(), "reading rates must not wait for the solve"
        release.set()
        solving.result()
    assert during == {"m": (1.0, 1)}
    assert analysis.rates_solved() == {"m": (2.0, 1)}


def test_a_solve_that_waited_through_a_rollover_solves_the_new_epoch(monkeypatch):
    """An epoch read before the lock would replace newer rates with older ones."""
    monkeypatch.setattr(analysis, "_cached_rates", lambda: {"m": (1.0, 1)})
    now = time.time()
    reached = threading.Event()

    class Lock:
        """The real lock, reporting when a thread is about to wait for it."""

        def __enter__(self):
            reached.set()
            lock.acquire()

        def __exit__(self, *exc):
            lock.release()

    lock = threading.Lock()
    monkeypatch.setattr(analysis, "_SOLVING", Lock())
    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        with lock:
            waiting = pool.submit(analysis.rates_warm)
            assert reached.wait(5)
            monkeypatch.setattr(analysis.time, "time", lambda: now + analysis.RATES_TTL)
        waiting.result()
    assert analysis._solved[0] == int((now + analysis.RATES_TTL) // analysis.RATES_TTL)


def test_an_earlier_clock_never_replaces_newer_rates(monkeypatch):
    answers = [{"m": (2.0, 1)}]
    monkeypatch.setattr(analysis, "_cached_rates", lambda: answers.pop())
    now = time.time()
    monkeypatch.setattr(analysis.time, "time", lambda: now + analysis.RATES_TTL)
    analysis.rates_warm()
    held = analysis._solved
    monkeypatch.setattr(analysis.time, "time", lambda: now)
    assert analysis.rates_fresh()
    assert analysis.rates_warm() == {"m": (2.0, 1)}
    assert analysis._solved is held


def test_warm_rates_are_not_solved_again(monkeypatch):
    solves = []
    monkeypatch.setattr(analysis, "_cached_rates", lambda: solves.append(1) or {"m": (2.0, 1)})
    assert not analysis.rates_fresh()
    analysis.rates_warm()
    assert analysis.rates_fresh()
    assert analysis.rates_warm() is analysis.rates_warm() and solves == [1]


# ----------------------------------------------------------------------- costs


@pytest.fixture
def solved(monkeypatch):
    """Claude Code's rate for one model, unlike that model's list price."""
    monkeypatch.setattr(analysis, "rates_solved", lambda: {"claude-opus-5-6": (3.0, 7)})


def test_claudes_own_calls_cost_their_solved_rate(call, solved):
    made = call(model="claude-opus-5-6", usage=Usage(cache_write=1_000_000), cache_1h=1_000_000)
    assert call_cost(made) == (pytest.approx(2.0 * 3.0), CostSource.RECONCILED)


@pytest.mark.parametrize("source", [Source.CODEX, Source.ANTIGRAVITY])
def test_another_agent_never_takes_claudes_solved_rate(call, tool, solved, source):
    made = call(source=source, model="claude-opus-5-6", usage=Usage(input=1_000_000))
    assert call_cost(made) == (pytest.approx(4.0), CostSource.ESTIMATED)
    calls = [call(at=at, source=source, model="claude-opus-5-6", usage=Usage(cache_read=size))
             for at, size in ((0.0, 0), (10.0, 1_000_000))]
    (blame,) = calls_attribution(calls, [tool(5, "Read")])
    assert blame.cost == pytest.approx(1.25 * 4.0)


def test_estimated_attribution_uses_the_models_own_cache_prices(call, tool):
    sizes = (0, 1_000_000, 1_000_000, 1_000_000)
    calls = [call(at=10.0 * i, source=Source.ANTIGRAVITY, model="gemini-4-neon-high",
                  usage=Usage(cache_read=size)) for i, size in enumerate(sizes)]
    (blame,) = calls_attribution(calls, [tool(5, "Read")])
    assert blame.carried == pytest.approx(1_000_000 * (1.25 + 0.1 * 2))
    # Gemini adds nothing for the write, and reads cost 0.05 of the input price.
    assert blame.cost == pytest.approx(3.0 * (1.0 + 0.05 * 2))


def test_attribution_prefers_claudes_solved_rate(call, tool, solved):
    calls = [call(at=at, model="claude-opus-5-6", usage=Usage(cache_read=size))
             for at, size in ((0.0, 0), (10.0, 1_000_000))]
    (blame,) = calls_attribution(calls, [tool(5, "Read")])
    assert blame.cost == pytest.approx(1.25 * 3.0)


def test_a_claude_model_with_no_solved_rate_is_estimated(call, solved):
    made = call(model="claude-sonnet-5-5", usage=Usage(output=1_000_000))
    assert call_cost(made) == (pytest.approx(10.0), CostSource.ESTIMATED)


def test_a_model_with_no_price_has_no_cost(call, tool):
    made = call(model="unlisted", usage=Usage(input=1_000_000))
    assert call_cost(made) == (None, None)
    calls = [call(at=at, model="unlisted", usage=Usage(cache_read=size))
             for at, size in ((0.0, 0), (10.0, 100))]
    (blame,) = calls_attribution(calls, [tool(5, "Read")])
    assert (blame.cost, blame.cost_source) == (None, None)


BILLED, LISTED, UNKNOWN = "claude-opus-5-6", "claude-sonnet-5-5", "unlisted"


@pytest.mark.parametrize(("models", "expected"), [
    ([], (0.0, None)),
    ([BILLED, BILLED], (6.0, CostSource.RECONCILED)),
    ([LISTED], (2.0, CostSource.ESTIMATED)),
    ([BILLED, LISTED], (5.0, CostSource.ESTIMATED)),
    ([BILLED, UNKNOWN], (3.0, CostSource.ESTIMATED)),
    ([LISTED, UNKNOWN], (2.0, CostSource.ESTIMATED)),
    ([UNKNOWN, UNKNOWN], (None, None)),
])
def test_a_sum_is_only_as_certain_as_its_parts(call, solved, models, expected):
    calls = [call(model=model, usage=Usage(input=1_000_000)) for model in models]
    assert calls_cost(calls) == expected
    if calls:  # Totals of totals, as reports make them, come to the same.
        assert costs_total([calls_cost(calls[:1]), *map(call_cost, calls[1:])]) == expected


def test_the_idle_premium_is_priced_for_the_agent_that_paid_it(call, solved):
    def idled(session, **kwargs):
        write = Usage(cache_write=1_000_000)
        return [call(at=at, session=session, usage=write, **kwargs) for at in (0.0, 1000.0)]

    billed = idled("a", model=BILLED)
    codex = idled("b", model="gpt-6.2-sol", source=Source.CODEX)
    dollars = {"billed": (1.25 - 0.1) * 3.0, "codex": (1.25 - 0.05) * 2.0}
    waste = calls_waste(billed, 300)
    assert (waste.premium_cost, waste.cost_source) == (
        pytest.approx(dollars["billed"]), CostSource.RECONCILED)
    waste = calls_waste(billed + codex, 300)
    assert (waste.premium_cost, waste.cost_source) == (
        pytest.approx(sum(dollars.values())), CostSource.ESTIMATED)
    assert calls_waste(idled("c", model=UNKNOWN), 300).premium_cost is None


def test_solved_rates_price_the_sessions_they_came_from_exactly(call):
    """Rates and call weights must share one unit, or the one-hour premium is charged twice."""
    usage = {"input_tokens": 1000, "cache_creation_input_tokens": 50_000, "output_tokens": 2000,
             "cache_creation": {"ephemeral_1h_input_tokens": 50_000}}
    billed = {"inputTokens": 1000, "cacheCreationInputTokens": 50_000, "outputTokens": 2000,
              "cacheCreationEphemeral1hInputTokens": 50_000, "costUSD": 0.444}
    write_records(
        analysis.CLAUDE_ROOT / "-proj" / "abc.jsonl",
        {"type": "assistant", "requestId": "r",
         "message": {"id": "m1", "model": "claude-opus-5-6", "usage": usage}},
        {"type": "cost-state", "modelUsage": {"claude-opus-5-6": billed}},
    )
    made = call(model="claude-opus-5-6", cache_1h=50_000,
                usage=Usage(input=1000, cache_write=50_000, output=2000))
    assert call_cost(made) == (pytest.approx(0.444), CostSource.RECONCILED)


# ------------------------------------------------------------------ subagents


def test_a_session_row_reports_the_main_threads_context_not_a_subagents(call):
    calls = [
        call(at=10.0, usage=Usage(cache_read=90_000), model="claude-opus-5"),
        call(at=20.0, usage=Usage(cache_read=5_000), model="claude-haiku-5", sidechain=True),
    ]
    (row,) = snapshot_table(Snapshot(at=30.0, calls=tuple(calls)))
    assert (row.ctx, row.model) == (90_000, "claude-opus-5")
    assert row.weight == sum(c.weight for c in calls), "subagent usage still counts"


def write_records(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records))


def assistant(message_id, output, **extra):
    return {"type": "assistant", "requestId": "r", **extra,
            "message": {"id": message_id, "model": "claude-opus-5",
                        "usage": {"output_tokens": output}}}


def test_reconcile_counts_subagent_transcripts_against_the_billed_total(tmp_path):
    from burn.analysis import _reconcile

    main = tmp_path / "-proj" / "abc.jsonl"
    write_records(main, assistant("m1", 100),
                  {"type": "cost-state", "modelUsage": {"claude-opus-5": {"outputTokens": 300}}})
    write_records(main.with_suffix("") / "subagents" / "agent-1.jsonl",
                  assistant("m2", 1, isSidechain=True), assistant("m2", 200, isSidechain=True))
    observed, billed, _ = _reconcile(main)
    assert observed == billed == 5.0 * 300


@pytest.mark.parametrize("source", ["ag", "cx"])
def test_hits_count_uncached_input_when_nothing_is_written(call, source):
    # Antigravity and Codex report no cache writes. Read over read-plus-write
    # would call any cached read a perfect hit.
    calls = [call(at=0.0, source=source, usage=Usage(input=100, cache_read=300))]
    (row,) = snapshot_table(Snapshot(at=10.0, calls=tuple(calls)))
    assert row.cache == 75.0


def test_session_report_hits_count_uncached_input(call):
    from rich.console import Console

    from burn.tui.views import report_session

    calls = [call(at=0.0, source="ag", session="g1", usage=Usage(input=100, cache_read=300))]
    console = Console(width=120, force_terminal=False, no_color=True)
    with console.capture() as captured:
        console.print(report_session(Snapshot(at=10.0, calls=tuple(calls)), "g1"))
    assert "75% hits" in captured.get()
