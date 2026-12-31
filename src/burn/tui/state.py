"""Interactive state and table rows.

:class:`View` is what the keyboard drives: a query, plus the cursor, panes and
prompts around it. :attr:`View.query` is the part that selects data.

A view is frozen; a keypress produces a new one. Selection is keyed by row
key, not index, so sorting/filtering/window changes never need to clamp or
slide the cursor onto a neighbouring row.
"""

from __future__ import annotations

import dataclasses
import enum
import time

from ..model import Row, Snapshot, Source
from ..query import Query, query_rows

__all__ = ["View"]


class Mode(enum.StrEnum):
    """What the keyboard is driving: the table, the help screen, or the filter prompt."""

    TABLE = "table"
    HELP = "help"
    FILTER = "filter"


class Panel(enum.StrEnum):
    """The detail shown beside a zoomed session."""

    TOOLS = "tools"
    TURNS = "turns"


# Sortable columns, in the order used by `s`: field name, column heading.
# The fields are query.SORT_FIELDS, which the command line offers without loading this package.
SORTS = (
    ("weight", "WEIGHT"),
    ("rate", "RATE"),
    ("cost", "$"),
    ("ctx", "CTX"),
    ("cache", "HIT"),
    ("think", "THINK"),
    ("session", "SESSION"),
)

AGENTS = (None, *Source)

MIN_WINDOW = 5
MAX_WINDOW = 7 * 24 * 60


@dataclasses.dataclass(frozen=True, slots=True)
class View:
    """State controlled by the keyboard."""

    window: int = 300  # minutes of history
    interval: float = 2.0  # seconds between samples
    limit: float = 0.0  # the 5h weighted-token allowance, if known
    sort: str = "weight"
    reverse: bool = True
    source: Source | None = None
    needle: str = ""
    selected: str | None = None
    paused: bool = False
    zoomed: bool = False
    panel: Panel = Panel.TOOLS
    mode: Mode = Mode.TABLE
    draft: str = ""
    started: float = dataclasses.field(default_factory=time.time)

    @property
    def query(self) -> Query:
        """The data this view shows, without the state of the screen around it."""
        return Query(
            window=self.window,
            source=self.source,
            needle=self.needle,
            sort=self.sort,
            reverse=self.reverse,
        )

    @property
    def seconds(self) -> float:
        return self.window * 60

    @property
    def filtering(self) -> bool:
        """Keys are typing into the filter prompt."""
        return self.mode is Mode.FILTER

    @property
    def helping(self) -> bool:
        """The help screen covers the table."""
        return self.mode is Mode.HELP


def view_rows(view: View, snapshot: Snapshot) -> list[Row]:
    """The filtered and sorted table."""
    return query_rows(view.query, snapshot)


def view_cursor(view: View, table: list[Row]) -> int:
    """The current selection, starting at the first row."""
    for index, row in enumerate(table):
        if row.key == view.selected:
            return index
    return 0


def table_viewport(table: list[Row], at: int, capacity: int) -> tuple[list[Row], int]:
    """Rows to draw while keeping the cursor visible."""
    if len(table) <= capacity:
        return table, 0
    offset = max(0, min(at - capacity // 2, len(table) - capacity))
    return table[offset : offset + capacity], offset
