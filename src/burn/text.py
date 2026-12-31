"""Read and shorten the strings the library handles: times, durations, session IDs."""

from __future__ import annotations

import datetime

__all__ = []


def iso_epoch(text: str | None) -> float | None:
    """Parse an ISO 8601 timestamp, or return None."""
    if not text:
        return None
    try:
        return datetime.datetime.fromisoformat(text).timestamp()
    except ValueError:
        return None


def seconds_span(seconds: float) -> str:
    """Format a duration as days, hours, minutes, or seconds."""
    seconds = max(seconds, 0)
    minutes = int(seconds // 60)
    days, rest = divmod(minutes, 1440)
    hours, mins = divmod(rest, 60)
    if days:
        return f"{days}d{hours:02d}h"
    if hours:
        return f"{hours}h{mins:02d}m"
    return f"{mins}m" if minutes else f"{int(seconds)}s"


def id_short(identifier: str) -> str:
    """Shorten a session ID; it's a grouping key, so keep 12 chars for collision resistance."""
    return identifier[:12]
