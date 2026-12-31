"""Print one view of a snapshot and return, in color or as plain ASCII."""

from __future__ import annotations

import functools
import io
import sys
from collections.abc import Callable, Sequence

from rich.console import Console, Group, RenderableType
from rich.text import Text

from ..model import Snapshot
from ..query import Query, query_snapshot, query_whole
from .dashboard import snapshot_dashboard
from .state import View
from .views import (
    report_audit,
    report_cost,
    report_session,
    report_tools,
    report_turns,
    report_waste,
)

__all__ = ["render_report"]

# Plain output: no screen to fit, so draw every row, and lines as wide as needed.
PLAIN_WIDTH = 200
PLAIN_HEIGHT = 10_000

# One ASCII character per glyph, so rendered columns keep their alignment.
ASCII = str.maketrans(
    {
        "▁": "_",
        "▂": ".",
        "▃": ":",
        "▄": "~",
        "▅": "=",
        "▆": "+",
        "▇": "*",
        "█": "#",
        "░": ".",
        "·": "-",
        "▸": ">",
        "⑂": "*",
        "▲": "^",
        "▼": "v",
        "▏": "|",
        "→": ">",
        "↑": "^",
        "↓": "v",
        "↵": "<",
        "…": "~",
        "—": "-",
    }
)


def render_report(
    name: str,
    snapshot: Snapshot,
    query: Query,
    view: View,
    targets: Sequence[str] = (),
    *,
    plain: bool = False,
) -> None:
    """Print the named view to stdout.

    ``view`` shapes the live frame; every other report is drawn from ``query``.
    """
    if plain:
        sys.stdout.write(_plain(_drawn(name, snapshot, query, view, targets, PLAIN_HEIGHT)))
        return
    console = Console()
    console.print(_drawn(name, snapshot, query, view, targets, console.size.height))


# -------------------------------------------------------------------- internals


def _drawn(
    name: str,
    snapshot: Snapshot,
    query: Query,
    view: View,
    targets: Sequence[str],
    height: int,
) -> RenderableType:
    """The named view, as something Rich can print."""
    exact = functools.partial(query_snapshot, query, snapshot)
    whole = functools.partial(query_whole, query, snapshot)
    chosen: dict[str, Callable[[], RenderableType]] = {
        "live": lambda: snapshot_dashboard(snapshot, view, height),
        "tools": lambda: report_tools(whole(), query.top),
        "turns": lambda: report_turns(exact(), query.top),
        "session": lambda: _details(whole(), targets),
        "cost": lambda: report_cost(exact(), query.window),
        "waste": lambda: report_waste(whole()),
        "verify": report_audit,
    }
    return chosen[name]()


def _details(snapshot: Snapshot, targets: Sequence[str]) -> RenderableType:
    """One detail report per target, separated by a blank line."""
    first, *others = targets or (None,)
    drawn = [report_session(snapshot, first)]
    for target in others:
        drawn += [Text(""), report_session(snapshot, target)]
    return Group(*drawn)


def _plain(renderable: RenderableType) -> str:
    """Render as ASCII text with no escape codes and no trailing blanks."""
    console = Console(
        file=io.StringIO(),
        width=PLAIN_WIDTH,
        color_system=None,
        force_terminal=False,
        highlight=False,
        emoji=False,
    )
    with console.capture() as captured:
        console.print(renderable)
    lines = captured.get().translate(ASCII).splitlines()
    return "".join(line.rstrip() + "\n" for line in lines)
