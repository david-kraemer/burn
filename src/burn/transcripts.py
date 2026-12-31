"""Read transcript records: the vocabulary the tailer and the billing audit share.

The tailer warms the billing rates, and the billing rates read transcripts.
Keeping the shared readers here lets each import what it needs, with no cycle.
"""

from __future__ import annotations

import json
import pathlib
from collections.abc import Iterable, Iterator

from .model import Usage

__all__ = []

CLAUDE_ROOT = pathlib.Path.home() / ".claude" / "projects"


def claude_usage(usage: dict) -> Usage:
    return Usage(
        input=usage.get("input_tokens") or 0,
        cache_write=usage.get("cache_creation_input_tokens") or 0,
        cache_read=usage.get("cache_read_input_tokens") or 0,
        output=usage.get("output_tokens") or 0,
    )


def transcript_records(path: pathlib.Path) -> Iterator[dict]:
    """Yield every record in a file."""
    try:
        with path.open(errors="replace") as handle:
            yield from lines_records(handle)
    except OSError:
        return


def lines_records(lines: Iterable[str]) -> Iterator[dict]:
    """Yield the JSON object on each line. Skip every other line."""
    for line in lines:
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            yield record
