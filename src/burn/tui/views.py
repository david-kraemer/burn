"""Render the drill-down views: each is a pure function of a snapshot.

The numbers come from :mod:`burn.query`; only their layout is decided here.
"""

from __future__ import annotations

import collections

from rich.console import Group, RenderableType
from rich.text import Text

from ..analysis import rates_solved, transcripts_audit
from ..model import CACHE_TTL, Snapshot, Source
from ..query import (
    calls_detail,
    calls_recreation,
    calls_spend,
    calls_turns,
    reconciliations_audit,
    snapshot_attribution,
)
from ..text import id_short, seconds_span
from .format import (
    epoch_stamp,
    model_label,
    number_quantity,
    percent_tint,
    series_resample,
    series_sparkline,
    text_trim,
)
from .widgets import widget_bar, widget_columns, widget_grid

__all__ = []


def report_tools(snapshot: Snapshot, top: int = 15) -> RenderableType:
    """Show context growth by tool."""
    blamed = snapshot_attribution(snapshot)
    if not blamed.tools:
        return Text("No attributable context growth in this window.", style="dim")

    table = widget_columns(
        [("TOOL", 20)],
        [("CALLS", 5), ("ADDED", 7), ("PER CALL", 8), ("CARRIED", 8), ("COST", 7)],
    )
    table.add_column("", width=10, no_wrap=True)

    grand = blamed.carried
    for blame in blamed.tools[:top]:
        share = blame.carried / max(grand, 1)
        table.add_row(
            text_trim(blame.name, 20),
            f"{blame.calls:,}",
            number_quantity(blame.added),
            number_quantity(blame.added / max(blame.calls, 1)),
            Text(number_quantity(blame.carried), style="bold"),
            f"${blame.cost:.2f}" if blame.cost else "·",
            Text(widget_bar(100 * share, 10), style=percent_tint(100 * share * 2)),
        )
    return Group(
        Text.assemble(
            ("Context burn by tool", "bold"),
            f"   {number_quantity(blamed.added)} added → "
            f"{number_quantity(grand)} weighted with re-reads",
        ),
        Text(""),
        table,
        Text(""),
        Text(
            "ADDED is context added by the tool. CARRIED is the weighted cost of "
            "caching it once plus every later re-read.",
            style="dim",
        ),
    )


def report_turns(snapshot: Snapshot, top: int = 15) -> RenderableType:
    """Show the most expensive prompts."""
    ranked = calls_turns(snapshot.calls)
    if not ranked:
        return Text("No prompts captured in this window.", style="dim")

    table = widget_columns(
        [("WHEN", 16), ("SESSION", 12)], [("CALLS", 5), ("WEIGHT", 7), ("COST", 6)]
    )
    table.add_column("PROMPT", width=38, no_wrap=True)

    for turn in ranked[:top]:
        table.add_row(
            epoch_stamp(turn.when),
            id_short(turn.session),
            str(turn.calls),
            Text(number_quantity(turn.weight), style="bold"),
            f"${turn.cost:.2f}" if turn.cost else "·",
            text_trim(" ".join(turn.prompt.split()), 38),
        )
    return Group(Text("Most expensive turns", style="bold"), Text(""), table)


def report_session(snapshot: Snapshot, target: str | None) -> RenderableType:
    """Show context, cache use, and tools for one session."""
    if not target:
        return Text("Usage: burn session <session-id-prefix>", style="dim")
    items = [c for c in snapshot.calls if c.session.startswith(target)]
    if not items:
        return Text(f"No calls for session {target!r} in this window.", style="dim")

    detail = calls_detail(items)
    used = detail.usage
    models: dict[str, float] = collections.defaultdict(float)
    for entry in used.models:
        models[model_label(entry.model)] += entry.weight

    facts = [
        ("session", f"{detail.session}  ·  {detail.projects[0]}  ·  {detail.source}"),
        ("span", f"{seconds_span(used.last - used.first)} over {used.calls} calls"),
        (
            "weighted",
            number_quantity(used.weight) + (f"  (~${used.cost:.2f})" if used.cost else ""),
        ),
        ("context", f"{number_quantity(detail.ctx)} now, peak {number_quantity(detail.peak)}"),
        ("cache", f"{used.cache:.0f}% hits, {number_quantity(used.cache_write)} re-created"),
        ("thinking", number_quantity(used.think)),
        (
            "models",
            ", ".join(
                f"{m} {number_quantity(w)}"
                for m, w in sorted(models.items(), key=lambda kv: -kv[1])
            ),
        ),
    ]
    if detail.compactions:
        facts.append(("compactions", f"{detail.compactions} (context discarded and rebuilt)"))
    if used.fanout:
        # Claude folds subagent transcripts into the parent session. Antigravity
        # writes each subagent its own brain/<uuid>/ conversation.
        where = (
            "subagents run as their own sessions, listed separately"
            if detail.source == Source.ANTIGRAVITY
            else "subagent transcripts are counted in this session"
        )
        facts.append(("fan-out", Text(f"yes — {where}", "yellow")))

    curve = series_resample([float(tokens) for tokens in detail.contexts], 56)
    low, high = min(curve), max(curve)
    return Group(
        Text("Session detail", style="bold"),
        Text(""),
        widget_grid(facts),
        Text(""),
        Text.assemble(
            "context  ",
            (series_sparkline(curve, high, low * 0.98), "cyan"),
            f"  {number_quantity(low)} → {number_quantity(high)}",
        ),
        Text(""),
        report_tools(Snapshot(snapshot.at, tuple(items), snapshot.tools), 10),
    )


def report_cost(snapshot: Snapshot, window: int) -> RenderableType:
    """Show estimated spend by model and project."""
    table = widget_columns([("MODEL", 26)], [("$/WEIGHTED Mtok", 16), ("SAMPLES", 8)])
    for model, (rate, samples) in sorted(rates_solved().items()):
        table.add_row(model_label(model), f"{rate:.2f}", str(samples))

    spend = widget_columns([("PROJECT", 24)], [("WEIGHT", 8), ("COST", 8)])
    for entry in calls_spend(snapshot.calls)[:15]:
        spend.add_row(
            f"{entry.source}  {text_trim(entry.project, 20)}",
            number_quantity(entry.weight),
            f"${entry.cost:.2f}" if entry.cost else "·",
        )

    return Group(
        Text("Effective rates", style="bold"),
        Text(
            "Rates are solved from Claude Code cost-state records, using only\n"
            "sessions with matching totals. Other models, and all Codex and\n"
            "Antigravity use, are estimated at list price; · means no known price.",
            style="dim",
        ),
        Text(""),
        table,
        Text(""),
        Text(f"Spend over the last {seconds_span(window * 60)}", style="bold"),
        Text(""),
        spend,
    )


def report_waste(snapshot: Snapshot) -> RenderableType:
    """Show cache tokens recreated after idle periods."""
    report = calls_recreation(snapshot.calls)
    summary = report.waste
    if not summary.total:
        return Text("No cache re-creation in this window.", style="dim")

    premium = "" if summary.premium_cost is None else f", ~${summary.premium_cost:.2f}"
    facts = widget_grid(
        [
            (
                "re-created after idle",
                f"{number_quantity(summary.idle_tokens)} over {summary.idle_events} resumes",
            ),
            (
                "re-created in flow",
                f"{number_quantity(summary.churn_tokens)} (new turns, unavoidable)",
            ),
            (
                "idle premium",
                f"{number_quantity(summary.premium)} weighted tokens{premium}",
            ),
            (
                "",
                Text(
                    f"{100 * summary.idle_tokens / summary.total:.0f}% of all cache creation "
                    f"followed a gap longer than {seconds_span(CACHE_TTL)}",
                    style="dim",
                ),
            ),
        ]
    )

    tiers = widget_columns(
        [("SESSION", 12)], [("5m TIER", 9), ("1h TIER", 9), ("IDLE RESUMES", 13)]
    )
    for entry in report.sessions[:10]:
        tiers.add_row(
            id_short(entry.session),
            number_quantity(entry.cache_5m),
            number_quantity(entry.cache_1h),
            str(entry.resumes),
        )

    return Group(
        Text("Cache re-creation", style="bold"),
        Text(""),
        facts,
        Text(""),
        tiers,
        Text(""),
        Text(
            "The 5m tier is recreated after each long idle period. The 1h tier "
            "costs more to write but lasts longer.",
            style="dim",
        ),
    )


def report_audit(threshold: float = 15.0) -> RenderableType:
    """Compare observed tokens with Claude's billed totals."""
    audit = reconciliations_audit(transcripts_audit())
    if not audit.entries:
        return Text("No closed sessions with cost-state records yet.", style="dim")

    table = widget_columns([("SESSION", 12)], [("OBSERVED", 9), ("BILLED", 9), ("UNSEEN", 7)])
    table.add_column("LIKELY CAUSE", width=24, no_wrap=True)
    # unseen > 0: burn saw fewer tokens than billed. < 0: burn overcounts.
    for entry in audit.entries:
        if abs(entry.unseen) < threshold:
            continue
        cause = (
            ("fan-out (Task/Workflow)" if entry.fanout else "background calls")
            if entry.unseen > 0
            else "burn overcounts vs. billed"
        )
        table.add_row(
            id_short(entry.session),
            number_quantity(entry.observed),
            number_quantity(entry.billed),
            Text(f"{entry.unseen:.0f}%", style=percent_tint(abs(entry.unseen))),
            cause,
        )

    return Group(
        table,
        Text(""),
        Text(
            f"{len(audit.entries)} closed sessions · median unseen {audit.median:.1f}% "
            f"· worst {audit.worst:.0f}%",
            style="bold",
        ),
    )
