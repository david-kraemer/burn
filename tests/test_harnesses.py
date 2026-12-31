"""Parsing each agent's transcript format."""

import json
import re

import pytest

from burn.adapters import HARNESSES, QUOTA_ADAPTERS, antigravity, base
from burn.adapters.antigravity import Carry as AntigravityCarry
from burn.adapters.antigravity import _parsed as _read_antigravity
from burn.adapters.base import expect_result
from burn.adapters.claude import Carry as ClaudeCarry
from burn.adapters.claude import _parsed as _read_claude
from burn.adapters.codex import Carry as CodexCarry
from burn.adapters.codex import _parsed as _read_codex
from burn.model import Source
from transcripts import (
    ag_plan,
    ag_result,
    ag_step,
    ag_user,
    bash,
    bash_result,
    claude_assistant,
    codex,
    token_count,
)

# --------------------------------------------------------------------- registry


def test_every_agent_has_one_harness_in_display_order():
    assert [harness.source for harness in HARNESSES] == list(Source)


def test_an_account_belongs_to_a_registered_agent():
    accounts = [adapter.source for adapter in QUOTA_ADAPTERS]
    assert len(set(accounts)) == len(accounts) and set(accounts) <= set(Source)
    assert all(adapter.timeout > 0 for adapter in QUOTA_ADAPTERS)


def test_every_agent_has_a_short_label_and_a_color_of_its_own():
    styles = [harness.style for harness in HARNESSES]
    assert all(re.fullmatch(r"\w{1,6}", style.label) for style in styles), "labels align"
    assert len({style.color for style in styles}) == len(styles)


def test_each_harness_carries_only_its_own_state(tmp_path):
    """No agent's parser can see, or be broken by, another's state."""
    path = tmp_path / "conversation" / "a" / "b" / "rollout-x.jsonl"
    seeds = [harness.seed(path) for harness in HARNESSES]
    assert len({type(seed) for seed in seeds}) == len(HARNESSES)
    held = {type(seed): set(type(seed).__dataclass_fields__) for seed in seeds}
    assert held[ClaudeCarry] == {"prompt", "pending"}
    assert held[CodexCarry] == {"session", "project", "model", "prompt", "pending", "total"}
    assert held[AntigravityCarry] == {"session", "prompt", "queue"}


def test_a_seed_is_new_for_each_file(tmp_path):
    path = tmp_path / "conversation" / "a" / "b" / "rollout-x.jsonl"
    for harness in HARNESSES:
        one, two = harness.seed(path), harness.seed(path)
        held = "queue" if harness.source == Source.ANTIGRAVITY else "pending"
        assert getattr(one, held) is not getattr(two, held)


# ----------------------------------------------------------------------- claude


def test_claude_call_carries_usage_project_and_session():
    fragment = _read_claude([claude_assistant()], ClaudeCarry())
    (_, call), = fragment.calls
    assert call.usage.input == 10
    assert call.usage.cache_read == 30
    assert call.session == "session-one-"
    assert call.project == "burn"


def test_claude_merges_the_records_of_one_call():
    # One API call is written as several records, each repeating the usage.
    lines = [claude_assistant(), claude_assistant(message={"content": [{"type": "text"}]})]
    fragment = _read_claude(lines, ClaudeCarry())
    assert len(fragment.calls) == 1


def test_claude_registers_tool_use_from_a_record_with_no_usage_of_its_own():
    # The later content-block records carry the tool_use blocks but no usage.
    # Dropping them loses every tool result that follows.
    carry = ClaudeCarry()
    _read_claude(
        [
            claude_assistant(),
            claude_assistant(
                message={"usage": None, "content": [{"type": "tool_use", "id": "t1",
                                                     "name": "Bash"}]}
            ),
        ],
        carry,
    )
    result = {
        "type": "user",
        "timestamp": "2026-09-11T12:00:02Z",
        "sessionId": "session-one",
        "message": {"content": [{"type": "tool_result", "tool_use_id": "t1",
                                 "content": "x" * 400}]},
    }
    fragment = _read_claude([result], carry)
    assert [t.name for t in fragment.tools] == ["Bash"]
    assert fragment.tools[0].size > 400


def test_claude_flags_fan_out():
    fragment = _read_claude(
        [claude_assistant(message={"content": [{"type": "tool_use", "id": "t", "name": "Task"}]})],
        ClaudeCarry(),
    )
    assert fragment.fanout == ("cc|m1|r1",)


def test_claude_ignores_synthetic_and_unusable_records():
    for unusable in ({"message": {"model": "<synthetic>"}}, {"timestamp": "not a date"}):
        assert _read_claude([claude_assistant(**unusable)], ClaudeCarry()).calls == ()


def test_claude_attaches_the_latest_user_prompt():
    carry = ClaudeCarry()
    _read_claude(
        [{"type": "user", "timestamp": "2026-09-11T11:59:00Z",
          "message": {"content": "why is this slow"}}],
        carry,
    )
    (_, call), = _read_claude([claude_assistant()], carry).calls
    assert call.prompt == "why is this slow"


def test_codex_call_inherits_model_and_project_from_earlier_headers():
    carry = CodexCarry(session="s")
    _read_codex(
        [
            codex("session_meta", {"session_id": "abcdefghij", "cwd": "/home/d/spade"}),
            codex("turn_context", {"model": "gpt-5.6-luna"}),
        ],
        carry,
    )
    fragment = _read_codex(
        [codex("event_msg", {"type": "token_count", "info": {"last_token_usage": {
            "input_tokens": 100, "cached_input_tokens": 90,
            "cache_write_input_tokens": 5, "output_tokens": 7, "total_tokens": 107}}})],
        carry,
    )
    (_, call), = fragment.calls
    assert (call.model, call.project, call.source) == ("gpt-5.6-luna", "spade", Source.CODEX)
    # Codex reports cached tokens inside the input count. Burn splits them out.
    assert (call.usage.input, call.usage.cache_read) == (10, 90)


def test_codex_windows_are_named_by_their_length_not_by_key():
    # For six weeks of one history the only gauge present was the seven-day
    # one, reported under the key "primary".
    fragment = _read_codex(
        [codex("event_msg", {"type": "token_count", "rate_limits": {
            "primary": {"used_percent": 12.0, "window_minutes": 10080}}})],
        CodexCarry(),
    )
    assert [(w.name, w.group, w.used_percent) for w in fragment.limits] == [
        ("7d00h", "weekly", 12.0)
    ]


def test_codex_windows_come_back_shortest_window_first():
    fragment = _read_codex(
        [codex("event_msg", {"type": "token_count", "rate_limits": {
            "primary": {"used_percent": 1.0, "window_minutes": 10080},
            "secondary": {"used_percent": 2.0, "window_minutes": 300}}})],
        CodexCarry(),
    )
    assert [(w.name, w.group) for w in fragment.limits] == [
        ("5h00m", "session"), ("7d00h", "weekly"),
    ]


def test_codex_limits_without_windows_do_not_replace_earlier_ones():
    def limits(primary, at):
        return codex("event_msg", {"type": "token_count", "rate_limits": {
            "primary": primary, "secondary": None}}, at=at)

    first, later = "2026-08-01T10:00:00Z", "2026-08-01T10:05:00Z"
    known = limits({"used_percent": 12.0, "window_minutes": 300}, first)
    fragment = _read_codex([known, limits(None, later)], CodexCarry())
    assert [w.used_percent for w in fragment.limits] == [12.0]
    assert fragment == _read_codex([known], CodexCarry()), "and they keep their own time"


def test_codex_pairs_tool_calls_with_their_output():
    carry = CodexCarry(session="s")
    fragment = _read_codex(
        [
            codex("response_item", {"type": "function_call", "call_id": "c1", "name": "exec"}),
            codex("response_item", {"type": "function_call_output", "call_id": "c1",
                                    "output": "hello"}),
        ],
        carry,
    )
    assert [t.name for t in fragment.tools] == ["exec"]


@pytest.mark.parametrize("harness", HARNESSES, ids=lambda harness: harness.source.name)
def test_malformed_lines_are_skipped_not_fatal(harness, tmp_path):
    carry = harness.seed(tmp_path / "conversation" / "a" / "b" / "rollout-x.jsonl")
    fragment = harness.parse(["{not json", "", json.dumps([1, 2])], carry)
    assert fragment.calls == () and fragment.tools == ()


# ------------------------------------------------------- streamed usage, subagents


def test_claude_keeps_the_final_usage_of_a_call_written_as_several_records():
    # Subagent transcripts write the first content block with a partial output
    # count; only the call's last record carries the final usage.
    partial = claude_assistant(message={"usage": {"input_tokens": 2, "output_tokens": 1}})
    final = claude_assistant(message={"usage": {"input_tokens": 2, "output_tokens": 247}})
    (_, call), = _read_claude([partial, final], ClaudeCarry()).calls
    assert call.usage.output == 247


def test_claude_marks_subagent_requests_as_sidechain():
    (_, call), = _read_claude([claude_assistant(isSidechain=True)], ClaudeCarry()).calls
    assert call.sidechain
    (_, call), = _read_claude([claude_assistant()], ClaudeCarry()).calls
    assert not call.sidechain


def test_codex_does_not_count_a_repeated_token_count_twice():
    # Codex re-emits token_count with an unchanged running total; the repeat
    # is not a new request.
    one = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    two = {"input_tokens": 300, "output_tokens": 30, "total_tokens": 330}
    events = [
        token_count("2026-11-03T20:51:49Z", one, one),
        token_count("2026-11-03T20:51:51Z", one, one),
        token_count("2026-11-03T20:52:30Z", two, {"input_tokens": 400, "output_tokens": 40,
                                                   "total_tokens": 440}),
    ]
    assert len(_read_codex(events, CodexCarry(session="s")).calls) == 2


def test_codex_repeat_split_across_reads_is_still_one_request():
    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    carry = CodexCarry(session="s")
    assert len(_read_codex([token_count("2026-11-03T20:51:49Z", usage, usage)], carry).calls) == 1
    assert _read_codex([token_count("2026-11-03T20:51:51Z", usage, usage)], carry).calls == ()


def test_unanswered_tool_calls_are_bounded_oldest_first(monkeypatch):
    monkeypatch.setattr(base, "MAX_PENDING", 3)
    carry = ClaudeCarry()
    _read_claude([bash(f"t{n}") for n in range(5)], carry)
    assert list(carry.pending) == ["t2", "t3", "t4"]
    results = [bash_result(f"t{n}") for n in range(5)]
    assert len(_read_claude(results, carry).tools) == 3
    assert carry.pending == {}


def test_malformed_tool_calls_do_not_displace_real_ones(monkeypatch):
    monkeypatch.setattr(base, "MAX_PENDING", 1)
    carry = ClaudeCarry()
    expect_result(carry.pending, "t1", "Bash")
    for call_id, name in ((None, "Bash"), ("t2", None), ("t3", "")):
        expect_result(carry.pending, call_id, name)
    assert carry.pending == {"t1": "Bash"}


def test_codex_and_antigravity_unanswered_calls_are_bounded(monkeypatch):
    monkeypatch.setattr(base, "MAX_PENDING", 3)
    monkeypatch.setattr(antigravity, "MAX_PENDING", 3)
    codex_carry, ag_carry = CodexCarry(), AntigravityCarry()
    _read_codex(
        [codex("response_item", {"type": "function_call", "call_id": n, "name": "exec"})
         for n in range(5)],
        codex_carry,
    )
    assert list(codex_carry.pending) == [2, 3, 4]
    _read_antigravity([ag_plan(1, "a", "b", "c", "d", "e")], ag_carry)
    assert list(ag_carry.queue) == ["c", "d", "e"]


# ------------------------------------------------------------------ antigravity


def test_antigravity_user_input_loses_its_wrapper():
    carry = AntigravityCarry(session="conv")
    _read_antigravity([ag_user(0, "audit the PR"), ag_plan(1)], carry)
    assert carry.prompt == "audit the PR"


def test_antigravity_input_without_a_wrapper_drops_its_metadata():
    carry = AntigravityCarry()
    _read_antigravity(
        [ag_step(0, "USER_INPUT", content="plain ask\n<ADDITIONAL_METADATA>x")], carry
    )
    assert carry.prompt == "plain ask"


def test_antigravity_tokens_map_to_uncached_input_and_cache_reads():
    fragment = _read_antigravity([ag_user(0, "go"), ag_plan(4)], AntigravityCarry(session="conv"))
    ((tag, call),) = fragment.calls
    assert tag == "ag|conv|4"
    assert call.source == Source.ANTIGRAVITY
    assert (call.session, call.project, call.model) == ("conv", "?", "gemini-4-neon-high")
    assert (call.usage.input, call.usage.cache_write, call.usage.cache_read,
            call.usage.output) == (2485, 0, 10050, 246)
    assert call.thinking == 0, "thinking is summary text, not a token count"
    assert call.prompt == "go" and not call.fanout and not call.sidechain


@pytest.mark.parametrize("change", [
    {"status": "RUNNING"}, {"created_at": "not a time"}, {"model": None}, {"step_index": None},
])
def test_antigravity_skips_unfinished_or_incomplete_steps(change):
    fragment = _read_antigravity([ag_plan(1, "read_file", **change)], AntigravityCarry())
    assert fragment.calls == ()


def test_antigravity_results_match_their_calls_in_order():
    fragment = _read_antigravity(
        [ag_plan(1, "read_file", "run_command"), ag_result(2, "abc"), ag_result(3, "defgh")],
        AntigravityCarry(session="conv"),
    )
    assert [(t.name, t.size, t.session) for t in fragment.tools] == [
        ("read_file", 3, "conv"), ("run_command", 5, "conv"),
    ]


def test_antigravity_queue_survives_a_split_read():
    carry = AntigravityCarry()
    _read_antigravity([ag_plan(1, "read_file", "run_command"), ag_result(2, "a")], carry)
    fragment = _read_antigravity([ag_result(3, "bb")], carry)
    assert [(t.name, t.size) for t in fragment.tools] == [("run_command", 2)]


def test_a_new_turn_drops_an_interrupted_turns_calls():
    fragment = _read_antigravity(
        [ag_plan(1, "run_command", "read_file"), ag_result(2, "a"),
         ag_user(3, "stop"), ag_plan(4, "grep_search"), ag_result(5, "bb")],
        AntigravityCarry(),
    )
    assert [t.name for t in fragment.tools] == ["run_command", "grep_search"]


def test_antigravity_result_without_a_call_is_ignored():
    assert _read_antigravity([ag_result(2, "orphan")], AntigravityCarry()).tools == ()


@pytest.mark.parametrize("name", ["invoke_subagent", "run_workflow", "swarm"])
def test_antigravity_fanout_tools_mark_the_call(name):
    fragment = _read_antigravity([ag_plan(1, "read_file", name)], AntigravityCarry(session="c"))
    ((tag, call),) = fragment.calls
    assert tag == "ag|c|1" and call.fanout
