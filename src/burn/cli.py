"""Parse arguments and render one view.

    burn                 live session monitor
    burn tools           context growth by tool
    burn turns           most expensive prompts
    burn session <id>... session detail
    burn cost            estimated spend
    burn waste           cache re-creation
    burn verify          compare observed and billed Claude tokens
    burn --json          one snapshot as JSON: quota windows and per-session rows
    burn --json --follow one compact JSON document per line, every --interval
    burn <view> --json   any view above as one JSON document

One-shot views print plain ASCII text, without colour, when stdout is not a
terminal, or with --plain.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from collections.abc import Callable

from .api import (
    SETTLE,
    burn_cost,
    burn_documents,
    burn_latest,
    burn_session,
    burn_tools,
    burn_turns,
    burn_verify,
    burn_waste,
    snapshot_read,
)
from .model import Snapshot, Source
from .query import SORT_FIELDS, Query

__all__ = []

LIVE = "live"
VIEWS = (LIVE, "tools", "turns", "session", "cost", "waste", "verify")


def main(argv: list[str] | None = None) -> None:
    spec = _parser()
    args = spec.parse_args(argv)
    # Parsed as text so a bad value lists the choices; held as the enum after.
    args.source = Source(args.source) if args.source else None
    if problem := _conflict(args):
        spec.error(problem)
    try:
        if args.follow:
            _follow(args)
        elif args.json:
            _dump(args)
        else:
            _show(args)
    except KeyboardInterrupt:
        # cbreak mode leaves ISIG enabled, so Ctrl-C arrives as SIGINT, not
        # as keys.QUIT's "\x03" byte. Quit exactly as "q" would.
        pass
    except BrokenPipeError:
        # The reader went away (`burn --json --follow | head -1`). Point stdout
        # at /dev/null so the interpreter's final flush cannot raise again.
        with contextlib.suppress(OSError, ValueError):
            os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


if __name__ == "__main__":
    main()


# -------------------------------------------------------------------- internals


def _conflict(args: argparse.Namespace) -> str | None:
    """Say why these arguments do not go together, if they do not."""
    live, session = args.view == LIVE, args.view == "session"
    if args.follow and not args.json:
        return "--follow needs --json"
    if args.follow and not live:
        return f"--follow streams the live view; it does not apply to {args.view!r}"
    if args.json and session and not (args.target and all(t.strip() for t in args.target)):
        return "session --json needs at least one session ID prefix, and none may be blank"
    # One stray word was always ignored in text; JSON must not look filtered by it.
    if not session and (len(args.target) > 1 or (args.json and args.target)):
        return f"session IDs apply to 'session', not {args.view!r}"
    if args.project is not None and (args.view == "verify" or (live and not args.json)):
        return f"--project does not apply to {args.view!r}" + (" without --json" if live else "")
    if args.cached and args.no_remote:
        return "--cached shows saved quota data, which --no-remote leaves out"
    if args.settle is not None:
        if args.cached or args.no_remote:
            return "--settle limits the wait for quota requests, and none would be made"
        if not live:
            return f"--settle does not apply to {args.view!r}, which requests no quota data"
        if not (args.json or args.once or args.plain):
            return "--settle needs --json, --once or --plain: the live screen never waits"
    return None


def _positive(kind: type, text: str, noun: str) -> int | float:
    """Parse a flag value, rejecting zero or negative numbers."""
    value = kind(text)
    if value <= 0:
        raise argparse.ArgumentTypeError(f"must be a positive {noun}")
    return value


def _positive_minutes(text: str) -> int:
    """Parse ``--window``: a non-positive value silently renders an empty, future-cutoff view."""
    return _positive(int, text, "number of minutes")


def _positive_seconds(text: str) -> float:
    """Parse ``--interval``: a non-positive value spins the live loop as fast as it can."""
    return _positive(float, text, "number of seconds")


def _positive_count(text: str) -> int:
    """Parse ``--top``: negative is valid Python slicing but not the intended "show top N"."""
    return _positive(int, text, "count")


def _non_negative(text: str) -> float:
    """Parse ``--settle``, or ``--limit``, where 0 means "unset"."""
    value = float(text)
    if not value >= 0:  # NaN included.
        raise argparse.ArgumentTypeError("must not be negative")
    return value


def _parser() -> argparse.ArgumentParser:
    spec = argparse.ArgumentParser(
        prog="burn",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    spec.add_argument("view", nargs="?", default=LIVE, choices=VIEWS)
    spec.add_argument(
        "target", nargs="*", help="with session: one or more session IDs or ID prefixes"
    )
    spec.add_argument(
        "--window", type=_positive_minutes, default=300, help="history in minutes (default: 300)"
    )
    spec.add_argument(
        "--interval", type=_positive_seconds, default=2.0, help="refresh interval in seconds"
    )
    spec.add_argument(
        "--limit",
        type=_non_negative,
        default=0.0,
        help="five-hour Claude allowance in weighted tokens (accepts 40e6)",
    )
    spec.add_argument("--sort", default="weight", choices=SORT_FIELDS)
    spec.add_argument("--once", action="store_true", help="print one live-view frame and exit")
    spec.add_argument(
        "--no-remote",
        action="store_true",
        help="read local transcripts; skip the quota request",
    )
    spec.add_argument(
        "--cached", action="store_true", help="show the last quota data saved; request none"
    )
    spec.add_argument(
        "--settle",
        type=_non_negative,
        metavar="SECONDS",
        help="with --json, --once or --plain, live view only: the longest to wait for quota "
        f"data (default: {SETTLE:g})",
    )
    spec.add_argument("--source", choices=[s.value for s in Source], help="show one agent only")
    spec.add_argument(
        "--project",
        help="show one project only, by exact name (not the live screen or verify); "
        "tools, session and waste keep whole sessions that ran in it",
    )
    spec.add_argument("--json", action="store_true", help="print the view as one JSON document")
    spec.add_argument(
        "--follow",
        action="store_true",
        help="with --json, live view only: print a document per line every --interval "
        "seconds until stopped",
    )
    spec.add_argument(
        "--plain",
        action="store_true",
        help="print ASCII without colour (the default when stdout is not a terminal)",
    )
    spec.add_argument(
        "--top", type=_positive_count, default=15, help="rows in detail views (default: 15)"
    )
    return spec


def _show(args: argparse.Namespace) -> None:
    """Draw the view on the terminal: the live screen until quit, or one report."""
    # Imported here so that --json, which draws nothing, never loads Rich.
    from .tui import View, console_monitor, render_report

    view = View(
        window=args.window,
        interval=args.interval,
        limit=args.limit,
        sort=args.sort,
        source=args.source,
    )
    plain = args.plain or not sys.stdout.isatty()
    # The live screen needs a terminal; piped, it prints one frame.
    if args.view == LIVE and not args.once and not plain:
        console_monitor(view, remote=not args.no_remote, cached=args.cached)
        return
    if args.view == "verify":
        snapshot = Snapshot()  # It reads the closed sessions itself, and nothing else.
    else:
        # The live view shows quota meters. It is the only view that requests
        # quota data, and with no later frame to show it in, waits for it.
        quota = _quota_flags(args) if args.view == LIVE else {}
        snapshot = snapshot_read(args.window, **quota)
    render_report(args.view, snapshot, _query(args), view, args.target, plain=plain)


def _query(args: argparse.Namespace) -> Query:
    """The data the arguments ask for."""
    return Query(
        window=args.window,
        source=args.source,
        project=args.project,
        sort=args.sort,
        top=args.top,
    )


def _quota_flags(args: argparse.Namespace) -> dict:
    """How the arguments say to get quota data, as the library's functions take it."""
    return {"remote": not args.no_remote, "cached": args.cached, "settle": args.settle}


def _dump(args: argparse.Namespace) -> None:
    """Print the requested view as one JSON document."""
    query = _query(args)
    chosen: dict[str, Callable[[], dict]] = {
        LIVE: lambda: burn_latest(
            args.window,
            source=args.source,
            project=args.project,
            sort=args.sort,
            **_quota_flags(args),
        ),
        "tools": lambda: burn_tools(query),
        "turns": lambda: burn_turns(query),
        "session": lambda: burn_session(args.target, query),
        "cost": lambda: burn_cost(query),
        "waste": lambda: burn_waste(query),
        "verify": burn_verify,
    }
    print(json.dumps(chosen[args.view]()))


def _follow(args: argparse.Namespace) -> None:
    """Print one compact JSON document per line, flushed, until stopped or the pipe closes."""
    for doc in burn_documents(
        args.window,
        interval=args.interval,
        source=args.source,
        project=args.project,
        sort=args.sort,
        **_quota_flags(args),
    ):
        sys.stdout.write(json.dumps(doc, separators=(",", ":")) + "\n")
        sys.stdout.flush()
