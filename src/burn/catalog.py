"""What each model costs at its provider's list price.

An estimate, never a bill: subscriptions, batch discounts, priority tiers and
regional surcharges are not in a transcript. Where Claude Code recorded what it
billed, :func:`burn.analysis.call_cost` prefers that.

Prices are US dollars per million tokens, standard tier, read on 2026-12-31 from

- https://platform.claude.com/docs/en/about-claude/pricing
- https://developers.openai.com/api/docs/pricing
- https://aistudio.google.com/docs/pricing and
  https://cloud.google.com/vertex-ai/generative-ai/pricing

Some models charge more for a long prompt: Claude Haiku 5.5 above 100k tokens,
Gemini 2.5 and 3.x Pro above 200k, and GPT-5.4 and later above 272k. The
catalog holds the short-prompt price, so it underestimates those requests.
"""

from __future__ import annotations

import dataclasses
import enum
import fnmatch
import functools
import re

from .model import Call

__all__ = ["CostSource", "ModelSpec"]


class CostSource(enum.StrEnum):
    """Where a dollar figure came from."""

    RECONCILED = "reconciled"  # Solved from the cost-state records Claude Code bills by.
    ESTIMATED = "estimated"  # Tokens at the provider's list price.


@dataclasses.dataclass(frozen=True, slots=True)
class ModelSpec:
    """A model's context window and list price. Cache prices are multiples of the input price."""

    context_window: int
    input_per_mtok: float
    output_per_mtok: float
    cache_write_5m_mult: float = 1.25
    cache_write_1h_mult: float = 2.0
    cache_read_mult: float = 0.1


@functools.lru_cache(maxsize=1024)
def catalog_spec(model: str) -> ModelSpec | None:
    """The spec of a model as a transcript names it, or None if the catalog has no price for it.

    A listed model wins, then its name without trailing dates and qualifiers such
    as ``-preview`` or ``-high``, in any order, then its family's current price.
    """
    name = _normal(model)
    while name not in _SPECS and (suffix := _SUFFIX.search(name)):
        name = name[: suffix.start()]
    if name in _SPECS:
        return _SPECS[name]
    return next((spec for family, spec in _FAMILIES if fnmatch.fnmatchcase(name, family)), None)


def catalog_cost(call: Call) -> float | None:
    """A request's dollars at list price, or None if the catalog has no price for its model."""
    spec = catalog_spec(call.model)
    if spec is None:
        return None
    usage = call.usage
    long_write = max(0, min(call.cache_1h, usage.cache_write))
    units = (
        usage.input
        + spec.cache_write_5m_mult * (usage.cache_write - long_write)
        + spec.cache_write_1h_mult * long_write
        + spec.cache_read_mult * usage.cache_read
    )
    return (units * spec.input_per_mtok + usage.output * spec.output_per_mtok) / 1e6


# -------------------------------------------------------------------- internals


def _normal(model: str) -> str:
    """Lowercase, without surrounding space, provider path or variant tag."""
    name = model.strip().lower().rsplit("/", 1)[-1]
    name = re.split(r"[:@\[]", name, maxsplit=1)[0]
    # Some routers write "claude-opus-4.5" for "claude-opus-4-5".
    return name.replace(".", "-") if name.startswith("claude-") else name


# One trailing part that names a release date, a release channel or a setting,
# not another price. Antigravity appends the effort level, and "tiered" to Hydrogen.
_SUFFIX = re.compile(
    r"""-(
        \d{8} | \d{4}-\d{2}-\d{2} | (preview|exp)-(\d{2}-\d{2}|\d{4})
        | codex | customtools | exp | latest | preview | thinking | tiered
        | minimal | low | medium | high | xhigh | max
    )$""",
    re.VERBOSE,
)

_CLAUDE = functools.partial(ModelSpec, 1_000_000)
_CLAUDE_200K = functools.partial(ModelSpec, 200_000)
# OpenAI has no one-hour tier, so both writes cost the same. Before GPT-5.6,
# writing to the cache cost no more than plain input.
_GPT = functools.partial(ModelSpec, 1_050_000, cache_write_5m_mult=1.25, cache_write_1h_mult=1.25)
_GPT_FREE_WRITE = functools.partial(ModelSpec, cache_write_5m_mult=1.0, cache_write_1h_mult=1.0)
# Gemini 4 starts to charge 1.25x for cache writes on 2027-01-12. Antigravity
# reports no cache writes, so the change would not show here.
_GEMINI = functools.partial(ModelSpec, 1_048_576, cache_write_5m_mult=1.0, cache_write_1h_mult=1.0)

_FABLE = _CLAUDE(8.0, 40.0, cache_read_mult=0.025)
_FABLE_5_1 = _CLAUDE(10.0, 50.0, cache_read_mult=0.025)
_FABLE_5 = _CLAUDE(10.0, 50.0)
_OPUS = _CLAUDE(4.0, 20.0, cache_read_mult=0.05)
_SONNET = _CLAUDE(2.0, 10.0, cache_read_mult=0.05)
_HAIKU = _CLAUDE(0.1, 0.5)
# Opus 4.5 cut the price of Opus 4 and 4.1 to a third.
_OPUS_4 = _CLAUDE_200K(15.0, 75.0)
_SONNET_4 = _CLAUDE_200K(3.0, 15.0)

_ASTRA = _GPT(8.0, 40.0, cache_read_mult=0.05)
_SOL = _GPT(2.0, 10.0, cache_read_mult=0.05)
_TERRA = _GPT(1.0, 5.0, cache_read_mult=0.05)
_LUNA = _GPT(0.1, 0.5)
_GPT_5 = _GPT_FREE_WRITE(400_000, 1.25, 10.0)
_GPT_5_2 = _GPT_FREE_WRITE(400_000, 1.75, 14.0)
_GPT_5_MINI = _GPT_FREE_WRITE(400_000, 0.25, 2.0)

_GEMINI_3_PRO = _GEMINI(2.0, 12.0)
# Gemini 3.6 to 3.8 Flash cost half this until 2027-01-01.
_GEMINI_FLASH = _GEMINI(1.5, 7.5)

_SPECS = {
    "claude-fable-5-2": _FABLE,
    "claude-mythos-5-2": _FABLE,
    "claude-fable-5-1": _FABLE_5_1,
    "claude-mythos-5-1": _FABLE_5_1,
    "claude-fable-5": _FABLE_5,
    "claude-mythos-5": _FABLE_5,
    # Its own model, not a preview of the Mythos 5 line. https://www.anthropic.com/glasswing
    "claude-mythos-preview": _CLAUDE(25.0, 125.0),
    "claude-opus-5-6": _OPUS,
    "claude-opus-5-5": _OPUS,
    "claude-opus-5": _CLAUDE(5.0, 25.0),
    "claude-opus-4-8": _CLAUDE(5.0, 25.0),
    "claude-opus-4-7": _CLAUDE(5.0, 25.0),
    "claude-opus-4-6": _CLAUDE(5.0, 25.0),
    "claude-opus-4-5": _CLAUDE_200K(5.0, 25.0),
    "claude-opus-4-1": _OPUS_4,
    "claude-opus-4-0": _OPUS_4,
    "claude-opus-4": _OPUS_4,
    "claude-sonnet-5-6": _SONNET,
    "claude-sonnet-5-5": _SONNET,
    "claude-sonnet-5": _CLAUDE(2.0, 10.0),
    "claude-sonnet-4-6": _CLAUDE(3.0, 15.0),
    "claude-sonnet-4-5": _SONNET_4,
    "claude-sonnet-4-0": _SONNET_4,
    "claude-sonnet-4": _SONNET_4,
    "claude-haiku-5-5": _HAIKU,
    "claude-haiku-4-5": _CLAUDE_200K(1.0, 5.0),
    # Retired and gone from the pricing page; these are their last list prices.
    "claude-3-7-sonnet": _SONNET_4,
    "claude-3-5-sonnet": _SONNET_4,
    "claude-3-5-haiku": _CLAUDE_200K(0.8, 4.0),
    "gpt-6.3-astra": _ASTRA,
    "gpt-6.2-astra": _ASTRA,
    "gpt-6-astra": _GPT(10.0, 50.0),
    "gpt-6.2-sol": _SOL,
    "gpt-6.1-sol": _SOL,
    "gpt-6-sol": _GPT(2.0, 10.0),
    "gpt-6.1-terra": _TERRA,
    "gpt-6-luna": _LUNA,
    "gpt-5.6-sol": _GPT(5.0, 30.0),
    "gpt-5.6-terra": _GPT(2.0, 12.0),
    "gpt-5.6-luna": _GPT(0.2, 1.2),
    "gpt-5.5": _GPT_FREE_WRITE(1_050_000, 5.0, 30.0),
    "gpt-5.4": _GPT_FREE_WRITE(1_050_000, 2.5, 15.0),
    "gpt-5.4-mini": _GPT_FREE_WRITE(400_000, 0.75, 4.5),
    "gpt-5.4-nano": _GPT_FREE_WRITE(400_000, 0.2, 1.25),
    "gpt-5.3": _GPT_5_2,
    "gpt-5.2": _GPT_5_2,
    "gpt-5.1": _GPT_5,
    "gpt-5.1-codex-mini": _GPT_5_MINI,
    "gpt-5": _GPT_5,
    "gpt-5-mini": _GPT_5_MINI,
    "gpt-5-codex-mini": _GPT_5_MINI,
    "gpt-5-nano": _GPT_FREE_WRITE(400_000, 0.05, 0.4),
    "gpt-4.1": _GPT_FREE_WRITE(1_047_576, 2.0, 8.0, cache_read_mult=0.25),
    "gpt-4.1-mini": _GPT_FREE_WRITE(1_047_576, 0.4, 1.6, cache_read_mult=0.25),
    "o3": _GPT_FREE_WRITE(200_000, 2.0, 8.0, cache_read_mult=0.25),
    "o4-mini": _GPT_FREE_WRITE(200_000, 1.1, 4.4, cache_read_mult=0.25),
    "codex-mini": _GPT_FREE_WRITE(200_000, 1.5, 6.0, cache_read_mult=0.25),
    "gemini-4-carbon": _GEMINI(4.0, 20.0, cache_read_mult=0.05),
    "gemini-4-neon": _GEMINI(3.0, 15.0, cache_read_mult=0.05),
    "gemini-4-hydrogen": _GEMINI(1.5, 7.5, cache_read_mult=0.05),
    "gemini-helium": _GEMINI(1.5, 7.5, cache_read_mult=0.05),
    "gemini-3.8-flash": _GEMINI_FLASH,
    "gemini-3.7-flash": _GEMINI_FLASH,
    "gemini-3.6-flash": _GEMINI_FLASH,
    "gemini-3.5-flash": _GEMINI(1.5, 9.0),
    "gemini-3.5-flash-lite": _GEMINI(0.3, 2.5),
    "gemini-3.1-pro": _GEMINI_3_PRO,
    "gemini-3.1-flash-lite": _GEMINI(0.25, 1.5),
    "gemini-3-pro": _GEMINI_3_PRO,
    "gemini-3-flash": _GEMINI(0.5, 3.0),
    "gemini-2.5-pro": _GEMINI(1.25, 10.0),
    "gemini-2.5-flash": _GEMINI(0.3, 2.5),
    "gemini-2.5-flash-lite": _GEMINI(0.1, 0.4),
}

# A release newer than this table most likely keeps its family's current price.
# Families whose members differ widely in price, such as Gemini Flash, have no
# entry: no figure is better than a wrong one.
_FAMILIES = (
    ("claude-fable*", _FABLE),
    ("claude-mythos*", _FABLE),
    ("claude-opus*", _OPUS),
    ("claude-sonnet*", _SONNET),
    ("claude-haiku*", _HAIKU),
    ("gpt-*-astra", _ASTRA),
    ("gpt-*-sol", _SOL),
    ("gpt-*-terra", _TERRA),
    ("gpt-*-luna", _LUNA),
)
