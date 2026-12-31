"""Rendering: every view must produce a frame from any snapshot, empty included."""

import dataclasses
import re

import pytest
from rich.console import Console

from burn.model import Credits, Quota, Reading, Snapshot, Source, Spend, Usage
from burn.tui import views
from burn.tui.dashboard import _scrollbar, snapshot_dashboard
from burn.tui.format import HEAT, percent_tint
from burn.tui.state import Mode, Panel, View, table_viewport
from burn.tui.widgets import widget_meter


def plain(renderable, width=120, height=40):
    console = Console(width=width, height=height, force_terminal=False, no_color=True)
    with console.capture() as captured:
        console.print(renderable)
    return captured.get()


@pytest.fixture
def busy(snapshot, call, tool):
    calls = [
        call(at=900.0, session="aaa", project="burn", usage=Usage(100, 200, 3000, 40),
             thinking=7, cache_1h=200, prompt="why is this slow"),
        call(at=950.0, session="aaa", project="burn", usage=Usage(0, 0, 3400, 60),
             prompt="why is this slow"),
        call(at=960.0, session="bbb", project="spade", source="cx",
             usage=Usage(50, 0, 900, 10)),
    ]
    return snapshot(
        calls=calls,
        tools=[tool(920.0, "Bash", session="aaa", size=800)],
        codex=[Quota("5h00m", "session", used_percent=17.0, resets_at=1789145166)],
    )


@pytest.mark.parametrize("render", [
    lambda s: views.report_tools(s),
    lambda s: views.report_turns(s),
    lambda s: views.report_session(s, "aaa"),
    lambda s: views.report_session(s, None),
    lambda s: views.report_session(s, "nosuch"),
    lambda s: views.report_cost(s, 300),
    lambda s: views.report_waste(s),
    lambda s: snapshot_dashboard(s, View()),
    lambda s: snapshot_dashboard(s, View(mode=Mode.HELP)),
    lambda s: snapshot_dashboard(s, View(zoomed=True, selected="cc|aaa|burn")),
    lambda s: snapshot_dashboard(s, View(zoomed=True, panel=Panel.TURNS, selected="cc|aaa|burn")),
    lambda s: snapshot_dashboard(s, View(source="cx")),
    lambda s: snapshot_dashboard(s, View(needle="nothing matches")),
    lambda s: snapshot_dashboard(s, View(limit=4e7)),
    lambda s: snapshot_dashboard(s, View(paused=True)),
])
def test_every_view_renders_from_a_full_snapshot(render, busy):
    assert plain(render(busy)).strip()


@pytest.mark.parametrize("render", [
    lambda s: views.report_tools(s),
    lambda s: views.report_turns(s),
    lambda s: views.report_session(s, "aaa"),
    lambda s: views.report_waste(s),
    lambda s: views.report_cost(s, 300),
    lambda s: snapshot_dashboard(s, View()),
])
def test_every_view_renders_from_an_empty_snapshot(render):
    assert plain(render(Snapshot(at=1000.0))) is not None


def test_the_dashboard_names_the_sessions_and_their_projects(busy):
    frame = plain(snapshot_dashboard(busy, View()))
    assert "aaa" in frame and "burn" in frame and "2 sessions" in frame


def test_the_filter_narrows_the_table_and_is_shown_in_the_masthead(busy):
    frame = plain(snapshot_dashboard(busy, View(needle="spade")))
    assert "/spade" in frame and "1 sessions" in frame and "aaa" not in frame


def test_the_agent_filter_drops_the_other_agents_sessions(busy):
    assert "bbb" not in plain(snapshot_dashboard(busy, View(source="cc")))


def test_a_codex_gauge_is_labelled_by_its_window_length(busy):
    assert "Codex 5h00m" in plain(snapshot_dashboard(busy, View()))


REPORTED = Reading(
    at=1000.0,
    windows=(
        Quota(name="5h", group="session", used_percent=2.0, resets_at=1789512599),
        Quota(name="week", group="weekly", used_percent=8.0, resets_at=1789797599, active=True),
        Quota(name="week", group="weekly", used_percent=6.0, resets_at=1789797599, scope="Fable"),
    ),
    spend=Spend(used=261.32, cap=750.0),
)


def test_reported_window_shows_its_percentage(busy, snapshot):
    frame = plain(snapshot_dashboard(snapshot(calls=busy.calls, reading=REPORTED), View()))
    assert "Claude 5h" in frame and "2.0%" in frame and "8.0%" in frame


def test_scoped_window_names_the_model(busy, snapshot):
    drawn = snapshot_dashboard(snapshot(calls=busy.calls, reading=REPORTED), View())
    assert "Fable" in plain(drawn)


def test_governing_window_is_marked(busy, snapshot):
    drawn = snapshot_dashboard(snapshot(calls=busy.calls, reading=REPORTED), View())
    assert "governing" in plain(drawn)


def test_credits_show_usage_and_cap(busy, snapshot):
    frame = plain(snapshot_dashboard(snapshot(calls=busy.calls, reading=REPORTED), View()))
    assert "$261.32 of $750.00" in frame


def test_reported_quota_replaces_local_estimate(busy, snapshot):
    """Do not show a local estimate with reported quota data."""
    reported = snapshot(calls=busy.calls, reading=REPORTED)
    assert "no --limit set" not in plain(snapshot_dashboard(reported, View()))
    assert "no --limit set" in plain(snapshot_dashboard(snapshot(calls=busy.calls), View()))


def test_empty_reading_uses_local_estimate(busy, snapshot):
    blank = snapshot(calls=busy.calls, reading=Reading(at=1000.0))
    assert "no --limit set" in plain(snapshot_dashboard(blank, View()))


def test_the_sorted_column_is_marked_in_the_header(busy):
    assert "WEIGHT▼" in plain(snapshot_dashboard(busy, View()))
    assert "CTX▲" in plain(snapshot_dashboard(busy, View(sort="ctx", reverse=False)))


def test_a_fan_out_session_is_marked(snapshot, call):
    marked = snapshot(calls=[call(at=1000.0, session="aaa", fanout=True)])
    assert "aaa⑂" in plain(snapshot_dashboard(marked, View()))


def test_session_columns_shorten_the_id(snapshot, call):
    """A whole ID is too long for a column. The detail view has room for a whole one."""
    whole = "01a252d4-6a29-70d2-9e78-bad17fc6baf1"
    shown = snapshot(calls=[call(at=at, session=whole, prompt="ask", fanout=True,
                                 usage=Usage(cache_write=9)) for at in (990.0, 1000.0)])
    assert "01a252d4-6a2⑂ " in plain(snapshot_dashboard(shown, View()))
    for report in (views.report_turns, views.report_waste):
        assert "01a252d4-6a2 " in plain(report(shown))
    assert whole in plain(views.report_session(shown, whole[:9]))


def test_the_zoom_pane_reports_a_session_with_nothing_in_the_window(busy):
    frame = plain(snapshot_dashboard(busy, View(zoomed=True, selected="cc|aaa|burn", window=0)))
    assert "no session selected" in frame or "no calls in this window" in frame


@pytest.mark.parametrize("reading", [None, REPORTED])
def test_dashboard_fits_available_height(reading, busy, snapshot, call):
    """The layout accounts for the number of reported windows."""
    crowded = snapshot(
        calls=[call(at=1000.0, session=f"s{n:03d}", usage=Usage(input=n)) for n in range(60)],
        quotas=busy.quotas,
        reading=reading,
    )
    assert len(plain(snapshot_dashboard(crowded, View()), height=24).splitlines()) <= 24


def test_the_scrollbar_says_what_is_off_screen():
    assert _scrollbar(total=50, drawn=10, offset=20).plain == "  ▲ 20 above   ▼ 20 below"
    assert _scrollbar(total=10, drawn=10, offset=0).plain == ""


def test_the_viewport_keeps_the_cursor_inside_itself():
    rows = list(range(100))
    shown, offset = table_viewport(rows, at=50, capacity=10)
    assert offset <= 50 < offset + len(shown)
    assert table_viewport(rows, at=0, capacity=10)[1] == 0
    assert table_viewport(rows, at=99, capacity=10)[1] == 90
    assert table_viewport(rows[:5], at=0, capacity=10) == (rows[:5], 0)


def test_pending_window_shows_no_value(busy, snapshot):
    import dataclasses

    waiting = snapshot(calls=busy.calls, reading=dataclasses.replace(REPORTED, pending=True))
    frame = plain(snapshot_dashboard(waiting, View()))
    assert "Claude 5h" in frame, "draw the row before its value is known"
    assert "2.0%" not in frame and "$261.32" not in frame


def test_pending_quota_says_how_old_its_values_are(busy, snapshot):
    """A stalled poll must be visible: name the age of the withheld values once."""
    import dataclasses

    stale = dataclasses.replace(REPORTED, pending=True)
    frame = plain(snapshot_dashboard(snapshot(at=1840.0, calls=busy.calls, reading=stale), View()))
    assert frame.count("as of 14m ago") == 1
    (five,) = [line for line in frame.splitlines() if "Claude 5h" in line]
    assert "as of 14m ago" in five
    current = plain(snapshot_dashboard(snapshot(calls=busy.calls, reading=REPORTED), View()))
    assert "as of" not in current


def brackets(frame):
    """Return each meter bar's line and column positions."""
    return [
        (n, line.index("["), line.index("]"))
        for n, line in enumerate(frame.splitlines())
        if "[" in line and "]" in line
    ]


def test_values_do_not_change_meter_positions(busy, snapshot):
    """Meter rows and columns stay fixed while values load."""
    import dataclasses

    pending = snapshot(calls=busy.calls, reading=dataclasses.replace(REPORTED, pending=True))
    waiting = plain(snapshot_dashboard(pending, View()))
    arrived = plain(snapshot_dashboard(snapshot(calls=busy.calls, reading=REPORTED), View()))
    assert len(waiting.splitlines()) == len(arrived.splitlines())
    assert brackets(waiting) == brackets(arrived)


def test_pending_quota_does_not_use_local_estimate(busy, snapshot):
    """The pending quota keeps the meter layout fixed."""
    import dataclasses

    waiting = snapshot(calls=busy.calls, reading=dataclasses.replace(REPORTED, pending=True))
    assert "no --limit set" not in plain(snapshot_dashboard(waiting, View()))


# ---------------------------------------------------------------- reset times


# A reset column: "Sat Nov 21 01:00", then "in  4d12h" or "    3m ago".
DATED = re.compile(r"\b[A-Z][a-z]{2} [A-Z][a-z]{2} [ \d]\d \d\d:\d\d\b")
COUNTDOWN = re.compile(r" (in +\S+|\S+ ago)\b")


def local(*fields):
    """Epoch of a wall-clock time in the local zone."""
    import datetime

    return datetime.datetime(*fields).timestamp()


def test_a_reset_today_still_carries_its_date():
    from burn.tui.format import epoch_deadline

    assert epoch_deadline(local(2026, 11, 16, 15, 30)).startswith("Mon Nov 16 15:30 ")


def test_reset_times_have_one_width():
    from burn.tui.format import epoch_deadline

    times = [local(2026, 11, 2, 1, 5), local(2026, 11, 21, 12, 59), local(2026, 11, 16, 9, 0)]
    assert len({len(epoch_deadline(t)) for t in [*times, None]}) == 1


def test_countdowns_have_one_width():
    from burn.tui.format import COUNTDOWN_WIDTH, epoch_countdown

    now = local(2026, 11, 16, 9, 0)
    shown = [epoch_countdown(now + s, now) for s in (30, 45 * 60, 3 * 3600, 4 * 86400 + 12 * 3600)]
    assert shown[-1] == "in  4d12h"
    assert {len(text) for text in shown} == {COUNTDOWN_WIDTH}
    assert epoch_countdown(now - 180, now) == "    3m ago"


def test_a_weekly_quota_meter_says_which_day_it_resets(busy, snapshot):
    now = local(2026, 11, 16, 9, 0)
    reading = Reading(at=now, windows=(
        Quota(name="5h", group="session", used_percent=2.0, resets_at=now + 3600),
        Quota(name="week", group="weekly", used_percent=8.0, resets_at=now + 3 * 86400),
    ))
    frame = plain(snapshot_dashboard(snapshot(at=now, calls=busy.calls, reading=reading), View()))
    (five,) = [line for line in frame.splitlines() if "Claude 5h" in line]
    (week,) = [line for line in frame.splitlines() if "Claude week" in line]
    assert "Mon Nov 16 10:00 " in five and "in  1h00m" in five
    assert "Thu Nov 19 09:00 " in week and "in  3d00h" in week
    assert DATED.search(five).start() == DATED.search(week).start()


def test_a_codex_gauge_resetting_on_another_day_carries_its_date(snapshot):
    now = local(2026, 11, 16, 9, 0)
    window = Quota("7d00h", "weekly", used_percent=5.0, resets_at=now + 2 * 86400)
    assert "Wed Nov 18" in plain(snapshot_dashboard(snapshot(at=now, codex=[window]), View()))


def test_scope_and_governing_trail_the_reset_columns(busy, snapshot):
    # Hours before the earliest reset, so countdowns take their real widths.
    at = min(window.resets_at for window in REPORTED.windows) - 5 * 3600
    frame = plain(snapshot_dashboard(snapshot(at=at, calls=busy.calls, reading=REPORTED), View()))
    lines = frame.splitlines()
    rows = [line for line in lines if line.startswith("Claude ") and DATED.search(line)]
    assert len(rows) == len(REPORTED.windows), "every quota window draws a dated row"
    assert len({DATED.search(line).start() for line in rows}) == 1
    assert len({COUNTDOWN.search(line).start() for line in rows}) == 1
    assert all(line.index("Fable") > line.index(" in ") for line in rows if "Fable" in line)


def test_turns_spanning_days_carry_their_dates(snapshot, call):
    """A bare clock cannot order turns from different days."""
    calls = [
        call(at=local(2026, 11, 14, 23, 50), session="aaa", prompt="saturday night"),
        call(at=local(2026, 11, 16, 9, 5), session="bbb", prompt="monday morning"),
    ]
    frame = plain(views.report_turns(snapshot(at=local(2026, 11, 16, 9, 10), calls=calls)))
    (saturday,) = [line for line in frame.splitlines() if "saturday night" in line]
    (monday,) = [line for line in frame.splitlines() if "monday morning" in line]
    assert saturday.startswith("Sat Nov 14 23:50")
    assert monday.startswith("Mon Nov 16 09:05")


def test_heat_runs_cool_to_hot_with_the_old_warning_thresholds():
    assert percent_tint(0) == HEAT[0][1]
    assert percent_tint(-5) == HEAT[0][1]
    assert percent_tint(100) == HEAT[-1][1]
    assert len({color for _, color in HEAT}) == len(HEAT) >= 6
    floors = [floor for floor, _ in HEAT]
    assert floors == sorted(floors) and {60, 85} <= set(floors)


def test_a_meter_colors_each_cell_by_its_own_band():
    meter = widget_meter(0.9, 20)
    fill = [str(span.style) for span in meter.spans if span.style != "dim"]
    assert fill[0] == percent_tint(0) and fill[-1] == percent_tint(90)
    # Bands appear in heat order, each once, and red covers only the cells past 85%.
    assert fill == [percent_tint(p) for p in sorted({p for p, _ in HEAT} & set(range(0, 90)))]
    red = next(span for span in meter.spans if str(span.style) == percent_tint(85))
    assert red.end - red.start == 1  # cell 17 of 20 (85-90%)
    calm = widget_meter(0.5, 20)
    assert percent_tint(60) not in {str(span.style) for span in calm.spans}


def test_a_meter_with_a_style_is_one_color():
    meter = widget_meter(0.9, 20, "dim")
    assert {str(span.style) for span in meter.spans} == {"dim"}


# ------------------------------------------------------------------ antigravity

GEMINI = Reading(
    at=1000.0,
    windows=(
        Quota("5h", "session", 2.0, resets_at=1789512599, scope="Gemini"),
        Quota("week", "weekly", 0.0, scope="Gemini"),
        Quota("5h", "session", 0.0, scope="Claude/GPT"),
        Quota("week", "weekly", 0.0, scope="Claude/GPT"),
    ),
    credits=Credits(remaining=1234),
)


def every_agent(snapshot, calls=(), reading=GEMINI, at=1000.0):
    return snapshot(
        at=at, calls=calls, reading=REPORTED,
        codex=[Quota("5h00m", "session", 17.0, resets_at=1789145166)],
        quotas={Source.ANTIGRAVITY: reading},
    )


def meter_lines(frame):
    prefixes = ("Claude ", "Codex ", "Gemini ")
    return [line for line in frame.splitlines() if line.startswith(prefixes)]


def test_every_agents_brackets_line_up(snapshot):
    frame = plain(snapshot_dashboard(every_agent(snapshot), View()))
    bracketed = [line for line in meter_lines(frame) if "[" in line]
    assert {line.split()[0] for line in bracketed} == {"Claude", "Codex", "Gemini"}
    assert {line.index("[") for line in bracketed} == {12}


def test_every_agents_reset_columns_line_up(snapshot):
    at = 1789512599 - 5 * 3600
    frame = plain(snapshot_dashboard(every_agent(snapshot, at=at), View()))
    dated = [line for line in meter_lines(frame) if DATED.search(line)]
    assert {line.split()[0] for line in dated} == {"Claude", "Codex", "Gemini"}
    assert len({DATED.search(line).start() for line in dated}) == 1


def test_meters_ignore_the_agent_filter(snapshot):
    frame = plain(snapshot_dashboard(every_agent(snapshot), View(source=Source.CODEX)))
    assert "Claude week" in frame and "Gemini 5h" in frame


def test_unused_claude_and_gpt_windows_are_hidden(snapshot):
    lines = meter_lines(plain(snapshot_dashboard(every_agent(snapshot), View())))
    agy = [line for line in lines if line.startswith("Gemini")]
    assert len(agy) == 3, "two Gemini windows and the credits"
    assert not any("Claude/GPT" in line for line in agy)


def test_a_used_claude_and_gpt_window_is_shown(snapshot):
    used = Quota("5h", "session", 4.0, resets_at=1789512599, scope="Claude/GPT")
    reading = dataclasses.replace(GEMINI, windows=(*GEMINI.windows[:2], used))
    frame = plain(snapshot_dashboard(every_agent(snapshot, reading=reading), View()))
    (row,) = [line for line in meter_lines(frame) if "Claude/GPT" in line]
    assert row.startswith("Gemini 5h") and "4.0%" in row


def test_an_unused_gemini_window_is_idle_not_unknown(snapshot):
    frame = plain(snapshot_dashboard(every_agent(snapshot), View()))
    (week,) = [line for line in meter_lines(frame) if line.startswith("Gemini week")]
    assert "idle" in week and "?" not in week


def test_gemini_windows_do_not_repeat_their_scope(snapshot):
    frame = plain(snapshot_dashboard(every_agent(snapshot), View()))
    gemini = [line for line in meter_lines(frame) if line.startswith("Gemini ")]
    assert gemini and all(line.count("Gemini") == 1 for line in gemini)


def test_agy_credits_show_the_balance_without_a_bar(snapshot):
    frame = plain(snapshot_dashboard(every_agent(snapshot), View()))
    (cred,) = [line for line in meter_lines(frame) if line.startswith("Gemini cred")]
    assert cred.rstrip() == "Gemini cred 1,234 remaining"


def test_pending_agy_credits_show_no_value(snapshot):
    pending = dataclasses.replace(GEMINI, pending=True)
    frame = plain(snapshot_dashboard(every_agent(snapshot, reading=pending, at=1840.0), View()))
    agy = [line for line in meter_lines(frame) if line.startswith("Gemini")]
    (cred,) = [line for line in agy if "cred" in line]
    assert "remaining" not in cred and cred.index("[") == 12
    assert "as of 14m ago" in agy[0]
    assert sum("as of" in line for line in agy) == 1
    assert not any("2.0%" in line for line in agy)


def test_no_agy_data_is_said_only_when_there_are_agy_sessions(snapshot, call):
    quiet = plain(snapshot_dashboard(snapshot(), View()))
    assert "Gemini" not in quiet
    busy = snapshot(calls=[call(at=990.0, source=Source.ANTIGRAVITY, model="gemini-4-neon")])
    frame = plain(snapshot_dashboard(busy, View()))
    (agy,) = [line for line in frame.splitlines() if line.startswith("Gemini")]
    (codex,) = [line for line in frame.splitlines() if line.startswith("Codex")]
    assert agy.index("no quota data") == codex.index("no rate-limit") == 12


def test_the_plain_frame_is_ascii(snapshot, call):
    from burn.tui.render import PLAIN_HEIGHT, _plain

    calls = [call(at=990.0, source=Source.ANTIGRAVITY, model="gemini-4-neon-high", fanout=True)]
    frame = _plain(snapshot_dashboard(every_agent(snapshot, calls=calls), View(), PLAIN_HEIGHT))
    assert frame.isascii()
    assert "Gemini cred 1,234 remaining" in frame
    assert "4-neon-h~" in frame, "the vendor prefix is dropped from the model"


def test_antigravity_sessions_take_their_own_colour(snapshot, call):
    from burn.tui.dashboard import COLORS

    assert COLORS[Source.ANTIGRAVITY] not in {COLORS[Source.CLAUDE], COLORS[Source.CODEX]}


def free_calls(call):
    """Antigravity calls in two sessions: the lighter one first. Their model has no known price."""
    return [
        call(at=900.0, session="light", source=Source.ANTIGRAVITY, model="unlisted",
             usage=Usage(output=10), prompt="light prompt"),
        call(at=910.0, session="heavy", source=Source.ANTIGRAVITY, model="unlisted",
             usage=Usage(output=10_000), prompt="heavy prompt", fanout=True),
    ]


def test_free_turns_rank_by_weight(snapshot, call):
    frame = plain(views.report_turns(snapshot(calls=free_calls(call))))
    assert frame.index("heavy prompt") < frame.index("light prompt")


def test_free_projects_rank_by_weight(snapshot, call):
    calls = [dataclasses.replace(c, project=c.session) for c in free_calls(call)]
    frame = plain(views.report_cost(snapshot(calls=calls), 300))
    assert frame.index("ag  heavy") < frame.index("ag  light")


def test_free_session_shows_no_dollar_estimate(snapshot, call):
    assert "0.00" not in plain(snapshot_dashboard(snapshot(calls=free_calls(call)), View()))
    frame = plain(views.report_session(snapshot(calls=free_calls(call)), "heavy"))
    (weighted,) = [line for line in frame.splitlines() if "weighted" in line]
    assert "$" not in weighted


@pytest.mark.parametrize(("source", "model"), [
    (Source.ANTIGRAVITY, "gemini-4-neon-high"), (Source.CODEX, "gpt-6.2-sol"),
])
def test_another_agents_session_shows_its_list_price(snapshot, call, source, model):
    calls = [call(source=source, model=model, usage=Usage(input=1_000_000))]
    price = {"gemini-4-neon-high": "$3.00", "gpt-6.2-sol": "$2.00"}[model]
    assert price in plain(views.report_session(snapshot(calls=calls), "s1"))
    assert price in plain(views.report_cost(snapshot(calls=calls), 300))


def test_antigravity_fan_out_points_to_separate_sessions(snapshot, call):
    frame = plain(views.report_session(snapshot(calls=free_calls(call)), "heavy"))
    assert "listed separately" in frame and "counted in this session" not in frame
