"""Parsing each agent's transcript format."""

import json
import re

import pytest

from burn.agents import (
    ACCOUNTS,
    HARNESSES,
    AntigravityHarness,
    ClaudeHarness,
    CodexHarness,
)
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
    parsed,
    seeded,
    token_count,
)

CLAUDE, CODEX, ANTIGRAVITY = ClaudeHarness(), CodexHarness(), AntigravityHarness()

# --------------------------------------------------------------------- registry


def test_every_agent_has_one_harness_in_display_order():
    assert [harness.source for harness in HARNESSES] == list(Source)


def test_an_account_belongs_to_a_registered_agent():
    accounts = [account.source for account in ACCOUNTS]
    assert len(set(accounts)) == len(accounts) and set(accounts) <= set(Source)
    assert all(account.timeout > 0 for account in ACCOUNTS)


def test_every_agent_has_a_short_label_and_a_color_of_its_own():
    styles = [harness.style for harness in HARNESSES]
    assert all(re.fullmatch(r"\w{1,6}", style.label) for style in styles), "labels align"
    assert len({style.color for style in styles}) == len(styles)


def test_each_harness_remembers_in_a_type_of_its_own():
    """No agent's parser can see, or be broken by, another's state."""
    kinds = [type(seeded(harness)) for harness in HARNESSES]
    assert len(set(kinds)) == len(HARNESSES)


def test_files_do_not_share_what_is_remembered():
    first, second = seeded(CLAUDE), seeded(CLAUDE)
    parsed(CLAUDE, [bash("t1")], first)
    assert parsed(CLAUDE, [bash_result("t1")], second).tools == ()
    assert len(parsed(CLAUDE, [bash_result("t1")], first).tools) == 1


# ----------------------------------------------------------------------- claude


def test_claude_call_carries_usage_project_and_session():
    fragment = parsed(CLAUDE, [claude_assistant()], seeded(CLAUDE))
    (_, call), = fragment.calls
    assert call.usage.input == 10
    assert call.usage.cache_read == 30
    assert call.session == "session-one-two-three"
    assert call.parent_session_id is None
    assert call.project == "burn"


def test_claude_merges_the_records_of_one_call():
    # One API call is written as several records, each repeating the usage.
    lines = [claude_assistant(), claude_assistant(message={"content": [{"type": "text"}]})]
    fragment = parsed(CLAUDE, lines, seeded(CLAUDE))
    assert len(fragment.calls) == 1


def test_claude_registers_tool_use_from_a_record_with_no_usage_of_its_own():
    # The later content-block records carry the tool_use blocks but no usage.
    # Dropping them loses every tool result that follows.
    carry = seeded(CLAUDE)
    parsed(
        CLAUDE,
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
    fragment = parsed(CLAUDE, [result], carry)
    assert [t.name for t in fragment.tools] == ["Bash"]
    assert fragment.tools[0].size > 400


def test_claude_flags_fan_out():
    fragment = parsed(
        CLAUDE,
        [claude_assistant(message={"content": [{"type": "tool_use", "id": "t", "name": "Task"}]})],
        seeded(CLAUDE),
    )
    assert fragment.fanout == ("cc|m1|r1",)


def test_claude_ignores_synthetic_and_unusable_records():
    for unusable in ({"message": {"model": "<synthetic>"}}, {"timestamp": "not a date"}):
        assert parsed(CLAUDE, [claude_assistant(**unusable)], seeded(CLAUDE)).calls == ()


def test_claude_attaches_the_latest_user_prompt():
    carry = seeded(CLAUDE)
    parsed(
        CLAUDE,
        [{"type": "user", "timestamp": "2026-09-11T11:59:00Z",
          "message": {"content": "why is this slow"}}],
        carry,
    )
    (_, call), = parsed(CLAUDE, [claude_assistant()], carry).calls
    assert call.prompt == "why is this slow"


def test_codex_call_inherits_model_and_project_from_earlier_headers():
    carry = seeded(CODEX, "s")
    parsed(
        CODEX,
        [
            codex("session_meta", {"session_id": "abcdefghij", "cwd": "/home/d/spade"}),
            codex("turn_context", {"model": "gpt-5.6-luna"}),
        ],
        carry,
    )
    fragment = parsed(
        CODEX,
        [codex("event_msg", {"type": "token_count", "info": {"last_token_usage": {
            "input_tokens": 100, "cached_input_tokens": 90,
            "cache_write_input_tokens": 5, "output_tokens": 7, "total_tokens": 107}}})],
        carry,
    )
    (_, call), = fragment.calls
    assert (call.model, call.project, call.source) == ("gpt-5.6-luna", "spade", Source.CODEX)
    # Codex reports cached tokens inside the input count. Burn splits them out.
    assert (call.usage.input, call.usage.cache_read) == (10, 90)


CHILD, PARENT = "01a252d4-6a29-70d2-9e78-bad17fc6baf1", "01a252b8-0d03-7a40-afd5-ad48a5222025"


@pytest.mark.parametrize(("thread", "parent"), [(CHILD, PARENT), (PARENT, None)])
def test_a_codex_session_knows_its_parent_but_not_its_grandparent(thread, parent):
    """A forked rollout opens with its own record, then repeats its parent's."""
    meta = [
        codex("session_meta", {"id": CHILD, "session_id": PARENT, "parent_thread_id": PARENT}),
        codex("session_meta", {"id": PARENT, "session_id": PARENT, "parent_thread_id": None}),
    ]
    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    made = [*meta, token_count("2026-11-03T20:51:49Z", usage, usage)]
    ((_, call),) = parsed(CODEX, made, seeded(CODEX, f"rollout-2026-12-07T18-26-22-{thread}")).calls
    assert (call.session, call.parent_session_id) == (thread, parent)


def test_codex_windows_are_named_by_their_length_not_by_key():
    # For six weeks of one history the only gauge present was the seven-day
    # one, reported under the key "primary".
    fragment = parsed(
        CODEX,
        [codex("event_msg", {"type": "token_count", "rate_limits": {
            "primary": {"used_percent": 12.0, "window_minutes": 10080}}})],
        seeded(CODEX),
    )
    assert [(w.name, w.group, w.used_percent) for w in fragment.limits] == [
        ("7d00h", "weekly", 12.0)
    ]


def test_codex_windows_come_back_shortest_window_first():
    fragment = parsed(
        CODEX,
        [codex("event_msg", {"type": "token_count", "rate_limits": {
            "primary": {"used_percent": 1.0, "window_minutes": 10080},
            "secondary": {"used_percent": 2.0, "window_minutes": 300}}})],
        seeded(CODEX),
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
    fragment = parsed(CODEX, [known, limits(None, later)], seeded(CODEX))
    assert [w.used_percent for w in fragment.limits] == [12.0]
    assert fragment == parsed(CODEX, [known], seeded(CODEX)), "and they keep their own time"


def test_codex_pairs_tool_calls_with_their_output():
    carry = seeded(CODEX, "s")
    fragment = parsed(
        CODEX,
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
    (_, call), = parsed(CLAUDE, [partial, final], seeded(CLAUDE)).calls
    assert call.usage.output == 247


def test_claude_marks_subagent_requests_as_sidechain():
    (_, call), = parsed(CLAUDE, [claude_assistant(isSidechain=True)], seeded(CLAUDE)).calls
    assert call.sidechain
    (_, call), = parsed(CLAUDE, [claude_assistant()], seeded(CLAUDE)).calls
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
    assert len(parsed(CODEX, events, seeded(CODEX, "s")).calls) == 2


def test_codex_repeat_split_across_reads_is_still_one_request():
    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    carry = seeded(CODEX, "s")
    assert len(parsed(CODEX, [token_count("2026-11-03T20:51:49Z", usage, usage)], carry).calls) == 1
    assert parsed(CODEX, [token_count("2026-11-03T20:51:51Z", usage, usage)], carry).calls == ()


def test_unanswered_tool_calls_are_bounded_oldest_first(monkeypatch):
    monkeypatch.setattr("burn.agents.base.MAX_PENDING", 3)
    carry = seeded(CLAUDE)
    parsed(CLAUDE, [bash(f"t{n}") for n in range(5)], carry)
    answered = [len(parsed(CLAUDE, [bash_result(f"t{n}")], carry).tools) for n in range(5)]
    assert answered == [0, 0, 1, 1, 1]


def test_malformed_tool_calls_do_not_displace_real_ones(monkeypatch):
    monkeypatch.setattr("burn.agents.base.MAX_PENDING", 1)
    carry = seeded(CLAUDE)
    malformed = [
        claude_assistant(message={"content": [{"type": "tool_use", "id": call_id, "name": name}]})
        for call_id, name in ((None, "Bash"), ("t2", None), ("t3", ""))
    ]
    parsed(CLAUDE, [bash("t1"), *malformed], carry)
    assert len(parsed(CLAUDE, [bash_result("t1")], carry).tools) == 1


def test_codex_and_antigravity_unanswered_calls_are_bounded(monkeypatch):
    monkeypatch.setattr("burn.agents.base.MAX_PENDING", 3)
    monkeypatch.setattr("burn.agents.antigravity.MAX_PENDING", 3)
    made = [codex("response_item", {"type": "function_call", "call_id": n, "name": f"exec{n}"})
            for n in range(5)]
    answers = [codex("response_item", {"type": "function_call_output", "call_id": n})
               for n in range(5)]
    assert [t.name for t in parsed(CODEX, made + answers).tools] == ["exec2", "exec3", "exec4"]
    steps = [ag_plan(1, "a", "b", "c", "d", "e"), *(ag_result(n, "x") for n in range(2, 7))]
    assert [t.name for t in parsed(ANTIGRAVITY, steps).tools] == ["c", "d", "e"]


# ------------------------------------------------------------------ antigravity


def test_antigravity_user_input_loses_its_wrapper():
    carry = seeded(ANTIGRAVITY, "conv")
    ((_, call),) = parsed(ANTIGRAVITY, [ag_user(0, "audit the PR"), ag_plan(1)], carry).calls
    assert call.prompt == "audit the PR"


def test_antigravity_input_without_a_wrapper_drops_its_metadata():
    asked = ag_step(0, "USER_INPUT", content="plain ask\n<ADDITIONAL_METADATA>x")
    ((_, call),) = parsed(ANTIGRAVITY, [asked, ag_plan(1)]).calls
    assert call.prompt == "plain ask"


def ag_message(index, sender):
    return ag_step(index, "SYSTEM_MESSAGE", content=(
        "The following is a <SYSTEM_MESSAGE> not actually sent by the user.\n\n<SYSTEM_MESSAGE>\n"
        f"[Message] timestamp=2026-12-23T21:35:35Z sender={sender} "
        "priority=MESSAGE_PRIORITY_HIGH content=You are the reviewer"))


@pytest.mark.parametrize(("opening", "parent"), [
    (ag_message(0, PARENT), PARENT),
    (ag_user(0, f"[Message] timestamp=x sender={PARENT} hello"), None),
    (ag_message(3, PARENT), None),  # A subagent reporting back to its parent.
])
def test_an_antigravity_subagent_opens_with_its_parents_message(opening, parent):
    carry = seeded(ANTIGRAVITY, "conv")
    parsed(ANTIGRAVITY, [opening], carry)
    ((_, call),) = parsed(ANTIGRAVITY, [ag_plan(4)], carry).calls
    assert call.parent_session_id == parent


def test_antigravity_tokens_map_to_uncached_input_and_cache_reads():
    fragment = parsed(ANTIGRAVITY, [ag_user(0, "go"), ag_plan(4)], seeded(ANTIGRAVITY, "conv"))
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
    fragment = parsed(ANTIGRAVITY, [ag_plan(1, "read_file", **change)], seeded(ANTIGRAVITY))
    assert fragment.calls == ()


def test_antigravity_results_match_their_calls_in_order():
    fragment = parsed(
        ANTIGRAVITY,
        [ag_plan(1, "read_file", "run_command"), ag_result(2, "abc"), ag_result(3, "defgh")],
        seeded(ANTIGRAVITY, "conv"),
    )
    assert [(t.name, t.size, t.session) for t in fragment.tools] == [
        ("read_file", 3, "conv"), ("run_command", 5, "conv"),
    ]


def test_antigravity_queue_survives_a_split_read():
    carry = seeded(ANTIGRAVITY)
    parsed(ANTIGRAVITY, [ag_plan(1, "read_file", "run_command"), ag_result(2, "a")], carry)
    fragment = parsed(ANTIGRAVITY, [ag_result(3, "bb")], carry)
    assert [(t.name, t.size) for t in fragment.tools] == [("run_command", 2)]


def test_a_new_turn_drops_an_interrupted_turns_calls():
    fragment = parsed(
        ANTIGRAVITY,
        [ag_plan(1, "run_command", "read_file"), ag_result(2, "a"),
         ag_user(3, "stop"), ag_plan(4, "grep_search"), ag_result(5, "bb")],
        seeded(ANTIGRAVITY),
    )
    assert [t.name for t in fragment.tools] == ["run_command", "grep_search"]


def test_antigravity_result_without_a_call_is_ignored():
    assert parsed(ANTIGRAVITY, [ag_result(2, "orphan")], seeded(ANTIGRAVITY)).tools == ()


@pytest.mark.parametrize("name", ["invoke_subagent", "run_workflow", "swarm"])
def test_antigravity_fanout_tools_mark_the_call(name):
    fragment = parsed(ANTIGRAVITY, [ag_plan(1, "read_file", name)], seeded(ANTIGRAVITY, "c"))
    ((tag, call),) = fragment.calls
    assert tag == "ag|c|1" and call.fanout
