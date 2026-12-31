"""List prices: finding a model by the name a transcript gives it, and pricing a request."""

import dataclasses

import pytest

from burn import CostSource, ModelSpec, burn_model_spec
from burn.catalog import _CLAUDE_SPECS, _GEMINI_SPECS, _GPT_SPECS, _SPECS, catalog_cost
from burn.model import Usage


def prices(model):
    spec = burn_model_spec(model)
    return spec and (spec.input_per_mtok, spec.output_per_mtok)


@pytest.mark.parametrize(("model", "listed"), [
    ("anthropic/claude-opus-4-5", "claude-opus-4-5"),
    ("openrouter/anthropic/claude-opus-4.5:thinking", "claude-opus-4-5"),
    ("openai/gpt-5-codex", "gpt-5"),
    ("google/gemini-2.5-pro", "gemini-2.5-pro"),
    ("models/gemini-2.5-flash-lite", "gemini-2.5-flash-lite"),
    ("Claude-Sonnet-4-5", "claude-sonnet-4-5"),
    ("claude-opus-4-20250514", "claude-opus-4"),
    ("claude-opus-4-1@20250805", "claude-opus-4-1"),
    ("claude-3-5-haiku-20241022", "claude-3-5-haiku"),
    ("claude-3-7-sonnet-latest", "claude-3-7-sonnet"),
    ("claude-opus-4-8[1m]", "claude-opus-4-8"),
    ("gpt-5-2025-08-07", "gpt-5"),
    ("gpt-5.1-codex-max", "gpt-5.1"),
    ("gpt-5.3-codex", "gpt-5.3"),
    ("gpt-5.4-codex-high", "gpt-5.4"),
    ("codex-mini-latest", "codex-mini"),
    ("gemini-3-pro-preview", "gemini-3-pro"),
    ("gemini-2.5-pro-preview-05-06", "gemini-2.5-pro"),
    ("gemini-2.5-flash-exp", "gemini-2.5-flash"),
    ("gemini-2.5-pro-exp-0827", "gemini-2.5-pro"),
    ("gemini-4-neon-high", "gemini-4-neon"),
    ("gemini-4-hydrogen-tiered-xhigh", "gemini-4-hydrogen"),
    ("claude-mythos-preview-20260407", "claude-mythos-preview"),
    ("  claude-opus-4-1\n", "claude-opus-4-1"),
])
def test_a_name_resolves_to_its_listed_model(model, listed):
    assert burn_model_spec(model) is _SPECS[listed]


@pytest.mark.parametrize(("model", "listed"), [
    ("claude-opus-4-20250514-thinking", "claude-opus-4"),
    ("claude-opus-4-20250514-high", "claude-opus-4"),
    ("claude-opus-4-thinking-20250514", "claude-opus-4"),
    ("claude-3-7-sonnet-20250219-thinking", "claude-3-7-sonnet"),
    ("gpt-5-2025-08-07-high", "gpt-5"),
    ("gpt-5-codex-2025-08-07-xhigh", "gpt-5"),
    ("gemini-2.5-pro-preview-05-06-thinking", "gemini-2.5-pro"),
    ("gemini-2.5-pro-thinking-preview-05-06", "gemini-2.5-pro"),
])
def test_dates_and_qualifiers_peel_off_in_any_order(model, listed):
    assert burn_model_spec(model) is _SPECS[listed]


def test_versions_of_one_family_keep_their_own_price():
    assert prices("claude-opus-4-1") == (15.0, 75.0)
    assert prices("claude-opus-4-5") == prices("claude-opus-5") == (5.0, 25.0)
    assert prices("claude-opus-5-6") == (4.0, 20.0)
    assert prices("gpt-5.1-codex-mini") != prices("gpt-5.1-codex")


@pytest.mark.parametrize(("model", "current"), [
    ("claude-opus-9", "claude-opus-5-6"),
    ("claude-sonnet-6-1-20280101", "claude-sonnet-5-6"),
    ("claude-haiku-9", "claude-haiku-5-5"),
    ("claude-opus-latest", "claude-opus-5-6"),
    ("claude-mythos-latest", "claude-mythos-5-2"),
    ("gpt-7-sol-high", "gpt-6.2-sol"),
])
def test_a_newer_release_takes_its_familys_current_price(model, current):
    assert burn_model_spec(model) is _SPECS[current]


@pytest.mark.parametrize("model", [
    "", "?", "high", "unlisted", "gpt-5.5-pro", "gpt-7-sol-pro", "gpt-oss-120b", "gemini-9-flash",
])
def test_an_unknown_model_has_no_price(model, call):
    assert burn_model_spec(model) is None
    assert catalog_cost(call(model=model, usage=Usage(input=100))) is None


def test_mythos_preview_keeps_its_own_price():
    # The family pattern would match it once "-preview" is peeled off.
    assert prices("claude-mythos-preview") == (25.0, 125.0)


def test_no_model_is_in_two_providers_tables():
    assert len(_SPECS) == len(_CLAUDE_SPECS) + len(_GPT_SPECS) + len(_GEMINI_SPECS)


def test_every_spec_is_plausible():
    for name, spec in _SPECS.items():
        assert spec.context_window >= 200_000, name
        assert 0 < spec.input_per_mtok < spec.output_per_mtok, name
        assert 0 < spec.cache_read_mult < 1 <= spec.cache_write_5m_mult, name
        assert spec.cache_write_5m_mult <= spec.cache_write_1h_mult, name


def test_a_spec_is_frozen_and_defaults_to_anthropics_cache_prices():
    spec = ModelSpec(200_000, 3.0, 15.0)
    assert (spec.cache_write_5m_mult, spec.cache_write_1h_mult, spec.cache_read_mult) == (
        1.25, 2.0, 0.1,
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.input_per_mtok = 1.0


def test_each_token_class_is_priced(call):
    million = 1_000_000
    for usage, cache_1h, dollars in [
        (Usage(input=million), 0, 4.0),
        (Usage(output=million), 0, 20.0),
        (Usage(cache_read=million), 0, 0.2),
        (Usage(cache_write=million), 0, 5.0),
        (Usage(cache_write=million), million, 8.0),
        (Usage(cache_write=million), million // 4, 5.75),
        (Usage(cache_write=million), 9 * million, 8.0),  # more than was written
        (Usage(cache_write=million), -million, 5.0),
        (Usage(), million, 0.0),
    ]:
        made = call(model="claude-opus-5-6", usage=usage, cache_1h=cache_1h)
        assert catalog_cost(made) == pytest.approx(dollars)


def test_openai_and_gemini_add_no_charge_for_a_write_they_do_not_surcharge(call):
    for model in ("gpt-5.4", "gemini-2.5-pro"):
        written = catalog_cost(call(model=model, usage=Usage(cache_write=1000)))
        assert written == catalog_cost(call(model=model, usage=Usage(input=1000)))


def test_cost_source_values_are_plain_words():
    assert [str(source) for source in CostSource] == ["reconciled", "estimated"]
