"""Argument parsing and view dispatch."""

import pytest
from rich.console import Console

from burn.cli import VIEWS, _parser, _query, main
from burn.model import Quota, Reading, Snapshot, Source, Usage
from burn.query import Query
from burn.tui.render import _drawn
from burn.tui.state import View


def plain(renderable):
    console = Console(width=110, height=40, force_terminal=False, no_color=True)
    with console.capture() as captured:
        console.print(renderable)
    return captured.get()


def drawn(snapshot, *argv):
    """The text the arguments draw from a snapshot."""
    args = _parser().parse_args(argv)
    view = View(source=args.source)
    return plain(_drawn(args.view, snapshot, _query(args), view, args.target, 40))


@pytest.fixture
def busy(snapshot, call, tool):
    return snapshot(
        at=1000.0,
        calls=[
            call(at=950.0, session="aaa", project="burn", usage=Usage(10, 20, 300, 40),
                 prompt="ask"),
            call(at=960.0, session="bbb", project="spade", source="cx",
                 usage=Usage(5, 0, 90, 1)),
        ],
        tools=[tool(955.0, "Bash", session="aaa")],
        quotas={Source.CODEX: Reading(at=990.0, windows=(Quota("7d00h", "weekly", 12.0),))},
    )


def test_the_default_view_is_live():
    assert _parser().parse_args([]).view == "live"


def test_scientific_notation_is_accepted_for_the_limit():
    assert _parser().parse_args(["--limit", "40e6"]).limit == 4e7


def test_an_unknown_view_is_rejected():
    with pytest.raises(SystemExit):
        _parser().parse_args(["nonsense"])


@pytest.mark.parametrize("name", [v for v in VIEWS if v != "verify"])
def test_every_view_dispatches_and_renders(name, busy):
    assert drawn(busy, name, *(["aaa"] if name == "session" else [])).strip()


def test_verify_reads_the_transcript_tree_not_the_snapshot(monkeypatch):
    from burn import analysis
    from burn.tui import views

    monkeypatch.setattr(analysis, "transcripts_audit", lambda: [])
    monkeypatch.setattr(views, "transcripts_audit", lambda: [])
    assert "No closed sessions" in drawn(Snapshot(), "verify")


def test_the_source_flag_narrows_the_one_shot_views(busy):
    assert "aaa" not in drawn(busy, "turns", "--source", "cx")


def test_once_prints_a_frame_and_returns(monkeypatch, capsys):
    from burn import cli

    monkeypatch.setattr(cli, "snapshot_read", lambda window, **how: Snapshot(at=1000.0))
    main(["--once"])
    assert "burn" in capsys.readouterr().out


def test_only_live_view_requests_quota(monkeypatch):
    from burn import cli

    asked = []
    monkeypatch.setattr(
        cli, "snapshot_read",
        lambda window, **how: asked.append((window, how)) or Snapshot(at=1000.0),
    )
    default = {"remote": True, "cached": False, "settle": None}
    main(["--once"])
    main(["--once", "--no-remote"])
    main(["--once", "--cached"])
    main(["--once", "--settle", "0"])
    main(["waste", "--window", "60", "--cached"])
    assert asked == [
        (300, default), (300, {**default, "remote": False}), (300, {**default, "cached": True}),
        (300, {**default, "settle": 0.0}), (60, {}),
    ]


@pytest.mark.parametrize("argv", [["--cached"], ["--settle", "0.5"], ["--cached", "--follow"]])
def test_quota_flags_reach_the_json_document(argv, monkeypatch, capsys):
    from burn import cli

    given = []
    monkeypatch.setattr(cli, "burn_latest", lambda *a, **how: given.append(how) or {})
    monkeypatch.setattr(cli, "burn_documents", lambda *a, **how: given.append(how) or [{}])
    main(["--json", *argv])
    (how,) = given
    settle = None if "--cached" in argv else 0.5
    assert (how["remote"], how["cached"], how["settle"]) == (True, "--cached" in argv, settle)


def test_verify_reads_only_the_closed_sessions(monkeypatch, capsys):
    """A sample would solve the billing rates first, and scan every transcript twice."""
    from burn import cli

    monkeypatch.setattr(cli, "snapshot_read", lambda *a, **k: pytest.fail("sampled"))
    main(["verify"])
    assert "No closed sessions" in capsys.readouterr().out


def test_json_document_lists_one_row_per_session(busy):
    from burn.api import burn_document

    doc = burn_document(busy, Query(window=60))
    assert {row["session"] for row in doc["sessions"]} == {"aaa", "bbb"}
    assert list(doc["quotas"]) == ["cx"]


# --------------------------------------------------------- programmatic output


def test_follow_without_json_is_rejected():
    with pytest.raises(SystemExit):
        main(["--follow"])


@pytest.fixture
def sampled(monkeypatch, busy):
    """Every command reads ``busy``; none reads the disk."""
    from burn import api, cli

    for module in (api, cli):
        monkeypatch.setattr(module, "snapshot_read", lambda window, **how: busy)


def document(capsys, *argv):
    import json

    main([*argv, "--json"])
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize(("argv", "key"), [
    (["tools"], "tools"), (["turns"], "turns"), (["session", "aaa"], "sessions"),
    (["cost"], "projects"), (["waste"], "sessions"), (["verify"], "sessions"),
    (["--no-remote"], "sessions"),
])
def test_every_view_prints_json(argv, key, sampled, capsys):
    doc = document(capsys, *argv)
    assert doc["schema"] == 3 and doc["at"] and isinstance(doc[key], list)
    assert argv == ["verify"] or doc["window_minutes"] == 300


def test_every_view_is_covered_by_the_json_dispatch(sampled, capsys):
    for name in VIEWS:
        assert document(capsys, name, *(["aaa"] if name == "session" else ["--no-remote"]))


def test_session_json_takes_several_targets(sampled, capsys):
    doc = document(capsys, "session", "aaa", "bbb", "zzz")
    assert doc["matched"] == {"aaa": ["aaa"], "bbb": ["bbb"], "zzz": []}
    assert len(doc["sessions"]) == 2


def test_json_reports_apply_the_filters(sampled, capsys):
    assert [t["session"] for t in document(capsys, "turns", "--source", "cc")["turns"]] == ["aaa"]
    assert document(capsys, "turns", "--source", "cx")["turns"] == []
    spent = document(capsys, "cost", "--project", "spade")["projects"]
    assert [entry["project"] for entry in spent] == ["spade"]
    rows = document(capsys, "--no-remote", "--project", "burn")["sessions"]
    assert [row["session"] for row in rows] == ["aaa"]


@pytest.mark.parametrize(("argv", "reason"), [
    (["tools", "--json", "--follow"], "--follow streams the live view"),
    (["session", "--json"], "at least one session ID"),
    (["session", "", "--json"], "none may be blank"),
    (["session", "aaa", "", "--json"], "none may be blank"),
    (["tools", "aaa", "--json"], "session IDs apply to 'session'"),
    (["tools", "aaa", "bbb"], "session IDs apply to 'session'"),
    (["verify", "--project", "burn"], "--project does not apply"),
    (["--project", "burn"], "--project does not apply"),
    (["--cached", "--no-remote"], "--no-remote leaves out"),
    (["--json", "--cached", "--settle", "1"], "none would be made"),
    (["--json", "--no-remote", "--settle", "1"], "none would be made"),
    (["tools", "--settle", "1"], "--settle does not apply to 'tools'"),
    (["--settle", "1"], "--settle needs --json, --once or --plain"),
    (["--json", "--settle", "-1"], "must not be negative"),
    (["--json", "--settle", "nan"], "must not be negative"),
])
def test_arguments_that_conflict_are_explained(argv, reason, sampled, capsys):
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    assert stopped.value.code == 2
    captured = capsys.readouterr()
    assert reason in captured.err and captured.out == ""


def test_session_without_a_target_prints_usage_in_text(sampled, capsys):
    main(["session"])
    assert capsys.readouterr().out == "Usage: burn session <session-id-prefix>\n"


def test_session_text_draws_each_target_as_it_draws_one(sampled, capsys):
    def text(*argv):
        main(["session", *argv])
        return capsys.readouterr().out

    assert text("aaa", "bbb", "zzz") == "\n".join([text("aaa"), text("bbb"), text("zzz")])


def test_the_project_flag_narrows_the_text_views(sampled, capsys):
    main(["cost", "--project", "spade"])
    out = capsys.readouterr().out
    assert "spade" in out and "burn" not in out


def test_json_keeps_the_sort_flag(sampled, capsys):
    import json

    main(["--json", "--no-remote", "--sort", "session", "--window", "60"])
    doc = json.loads(capsys.readouterr().out)
    assert [row["session"] for row in doc["sessions"]] == ["bbb", "aaa"]
    assert doc["window_minutes"] == 60


def test_follow_prints_one_compact_document_per_line(monkeypatch, capsys, busy):
    import json

    from burn import burn_document, cli

    def documents(window, **kwargs):
        for _ in range(3):
            yield burn_document(busy, Query(window=window))

    monkeypatch.setattr(cli, "burn_documents", documents)
    main(["--json", "--follow", "--no-remote"])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and all(" " not in line for line in lines)
    assert all(json.loads(line)["sessions"] for line in lines)


def follower(tmp_path):
    """A real ``burn --json --follow`` process over an empty home directory."""
    import os
    import subprocess
    import sys

    env = {**os.environ, "HOME": str(tmp_path)}
    return subprocess.Popen(
        [sys.executable, "-m", "burn", "--json", "--follow", "--no-remote", "--interval", "0.05"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env,
    )


def test_follow_exits_quietly_when_the_reader_goes_away(tmp_path):
    process = follower(tmp_path)
    assert process.stdout.readline().startswith(b"{")
    process.stdout.close()  # `| head -1`
    assert process.wait(10) == 0
    assert process.stderr.read() == b""


def test_follow_exits_quietly_on_interrupt(tmp_path):
    import signal

    process = follower(tmp_path)
    assert process.stdout.readline().startswith(b"{")
    process.send_signal(signal.SIGINT)
    assert process.wait(10) == 0
    assert b"Traceback" not in process.stderr.read()


# ---------------------------------------------------------------- plain text


@pytest.mark.parametrize("name", ["tools", "turns", "session", "cost", "waste"])
def test_piped_views_print_plain_ascii(name, monkeypatch, capsys, busy):
    from burn import cli

    monkeypatch.setattr(cli, "snapshot_read", lambda window, **how: busy)
    main([name, "aaa"] if name == "session" else [name])
    out = capsys.readouterr().out
    assert out.strip() and out.isascii() and "\x1b" not in out
    assert all(line == line.rstrip() for line in out.splitlines())


def test_plain_rendering_maps_glyphs_one_for_one():
    from rich.text import Text

    from burn.tui.render import _plain as flat

    assert flat(Text("██░░ ▁▂▇ · ▸ → …")) == "##.. _.* - > > ~\n"


def test_a_terminal_gets_the_live_screen(monkeypatch):
    """The command looks the screen up when it runs, so it must still find and call it."""
    from burn import cli, tui

    opened = []

    def screen(view, remote=True, *, cached=False):
        opened.append((view.window, view.sort, view.limit, remote, cached))

    monkeypatch.setattr(cli.sys.stdout, "isatty", lambda: True, raising=False)
    monkeypatch.setattr(tui, "console_monitor", screen)
    main(["--no-remote", "--window", "60", "--sort", "ctx", "--limit", "4e7"])
    main(["--cached"])
    assert opened == [(60, "ctx", 4e7, False, False), (300, "weight", 0.0, True, True)]


def test_a_piped_live_view_prints_one_frame_instead_of_taking_the_screen(monkeypatch, capsys):
    from burn import cli, tui

    monkeypatch.setattr(cli, "snapshot_read", lambda window, **how: Snapshot(at=1000.0))
    monkeypatch.setattr(tui, "console_monitor", lambda *a, **k: pytest.fail("took the screen"))
    main(["--no-remote"])
    assert capsys.readouterr().out.startswith("burn ")
