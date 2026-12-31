"""Parsing both transcript formats, and tailing files as they grow."""

import asyncio
import json
import os
import threading
import time

import pytest

from burn.ingest import Carry, Tailer, _read_antigravity, _read_claude, _read_codex, _tail
from burn.model import Source


def claude_assistant(**overrides):
    record = {
        "type": "assistant",
        "timestamp": "2026-09-11T12:00:00Z",
        "sessionId": "session-one-two-three",
        "cwd": "/home/d/projects/burn",
        "requestId": "r1",
        "message": {
            "id": "m1",
            "model": "claude-opus-5",
            "usage": {
                "input_tokens": 10,
                "cache_creation_input_tokens": 20,
                "cache_read_input_tokens": 30,
                "output_tokens": 40,
            },
            "content": [],
        },
    }
    record["message"].update(overrides.pop("message", {}))
    record.update(overrides)
    return record


def test_claude_call_carries_usage_project_and_session():
    fragment = _read_claude([claude_assistant()], Carry())
    (_, call), = fragment.calls
    assert call.usage.input == 10
    assert call.usage.cache_read == 30
    assert call.session == "session-one-"
    assert call.project == "burn"


def test_claude_merges_the_records_of_one_call():
    # One API call is written as several records, each repeating the usage.
    lines = [claude_assistant(), claude_assistant(message={"content": [{"type": "text"}]})]
    fragment = _read_claude(lines, Carry())
    assert len(fragment.calls) == 1


def test_claude_registers_tool_use_from_a_record_with_no_usage_of_its_own():
    # The later content-block records carry the tool_use blocks but no usage.
    # Dropping them loses every tool result that follows.
    carry = Carry()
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
        Carry(),
    )
    assert fragment.fanout == ("cc|m1|r1",)


def test_claude_ignores_synthetic_and_unusable_records():
    assert _read_claude([claude_assistant(message={"model": "<synthetic>"})], Carry()).calls == ()
    assert _read_claude([claude_assistant(timestamp="not a date")], Carry()).calls == ()


def test_claude_attaches_the_latest_user_prompt():
    carry = Carry()
    _read_claude(
        [{"type": "user", "timestamp": "2026-09-11T11:59:00Z",
          "message": {"content": "why is this slow"}}],
        carry,
    )
    (_, call), = _read_claude([claude_assistant()], carry).calls
    assert call.prompt == "why is this slow"


def codex(kind, payload, at="2026-09-11T12:00:00Z"):
    return {"type": kind, "timestamp": at, "payload": payload}


def test_codex_call_inherits_model_and_project_from_earlier_headers():
    carry = Carry(session="s")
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
        Carry(),
    )
    assert [(w.name, w.group, w.used_percent) for w in fragment.limits] == [
        ("7d00h", "weekly", 12.0)
    ]


def test_codex_windows_come_back_shortest_window_first():
    fragment = _read_codex(
        [codex("event_msg", {"type": "token_count", "rate_limits": {
            "primary": {"used_percent": 1.0, "window_minutes": 10080},
            "secondary": {"used_percent": 2.0, "window_minutes": 300}}})],
        Carry(),
    )
    assert [(w.name, w.group) for w in fragment.limits] == [
        ("5h00m", "session"), ("7d00h", "weekly"),
    ]


def test_codex_pairs_tool_calls_with_their_output():
    carry = Carry(session="s")
    fragment = _read_codex(
        [
            codex("response_item", {"type": "function_call", "call_id": "c1", "name": "exec"}),
            codex("response_item", {"type": "function_call_output", "call_id": "c1",
                                    "output": "hello"}),
        ],
        carry,
    )
    assert [t.name for t in fragment.tools] == ["exec"]


def test_malformed_lines_are_skipped_not_fatal():
    from burn.ingest import _parse

    assert _parse(["{not json", "", json.dumps([1, 2])], "cc", Carry()).calls == ()


def test_tail_returns_only_whole_lines_and_resumes_where_it_stopped(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("one\ntwo\npar")
    lines, offset = _tail(path, 0)
    assert lines == ["one", "two"]

    path.write_text("one\ntwo\npartial\n")
    lines, offset = _tail(path, offset)
    assert lines == ["partial"]

    assert _tail(path, offset) == ([], offset)


def test_tail_restarts_when_a_file_shrinks(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("aaaa\nbbbb\n")
    _, offset = _tail(path, 0)
    path.write_text("cc\n")
    assert _tail(path, offset)[0] == ["cc"]


def test_tail_of_a_missing_file_is_silent(tmp_path):
    assert _tail(tmp_path / "gone.jsonl", 0) == ([], 0)


# ------------------------------------------------------------ quota polling
#
# Each test runs one Tailer with asyncio.run. Poll order affects the contract.
# Each test therefore uses an event loop.


def fake_reading(percent):
    from burn.model import Quota, Reading

    return Reading(at=0.0, windows=(Quota(name="5h", group="session", used_percent=percent),))


@pytest.fixture
def polls(monkeypatch):
    """Disable transcript reads and return scripted quota responses."""
    from burn import ingest

    monkeypatch.setattr(ingest, "_transcripts", lambda horizon: [])
    taken, answers = [], []

    def poll():
        taken.append(len(taken))
        return answers[len(taken) - 1]

    monkeypatch.setattr(ingest, "quota_reading", poll)
    monkeypatch.setattr(ingest, "ag_reading", lambda: None)
    return taken, answers


def sampled(tailer, times=1):
    """Sample and wait for quota data."""

    async def run():
        for _ in range(times):
            snapshot = await tailer.sample(300, settle=5.0)
        return snapshot

    return asyncio.run(run())


def test_first_sample_reports_quota(polls):
    taken, answers = polls
    answers.append(fake_reading(1.0))
    tailer = Tailer()
    assert sampled(tailer).quotas.get(Source.CLAUDE).windows[0].used_percent == 1.0
    assert taken == [0]


def test_quota_is_not_polled_for_each_frame(polls):
    taken, answers = polls
    answers.extend(fake_reading(float(n)) for n in range(5))
    sampled(Tailer(), times=5)
    assert len(taken) == 1, "refreshes must not set the request interval"


def test_failed_poll_keeps_last_reading(polls, monkeypatch):
    from burn import ingest

    taken, answers = polls
    answers.extend([fake_reading(7.0), None])
    monkeypatch.setattr(ingest, "QUOTA_TTL", 0.0)
    tailer = Tailer()
    assert sampled(tailer, times=2).quotas.get(Source.CLAUDE).windows[0].used_percent == 7.0
    assert len(taken) == 2


def test_poll_error_does_not_stop_sampling(polls, monkeypatch):
    from burn import ingest

    def explode():
        raise RuntimeError("network error")

    monkeypatch.setattr(ingest, "quota_reading", explode)
    assert sampled(Tailer()).quotas.get(Source.CLAUDE) is None


def test_no_remote_skips_quota_poll(polls):
    taken, answers = polls
    answers.append(fake_reading(1.0))
    assert sampled(Tailer(remote=False)).quotas.get(Source.CLAUDE) is None
    assert taken == []


def test_quota_wait_ends_at_deadline(polls, monkeypatch):
    """A stalled request must not block the terminal."""
    from burn import ingest

    release = threading.Event()
    monkeypatch.setattr(ingest, "quota_reading", lambda: release.wait(30))

    async def run():
        tailer = Tailer()
        started = time.monotonic()
        # Measure inside the loop. asyncio.run() also waits for the worker
        # thread. That wait is outside the sample deadline.
        snapshot = await tailer.sample(300, settle=0.05)
        waited = time.monotonic() - started
        release.set()
        return waited, snapshot

    waited, snapshot = asyncio.run(run())
    assert waited < 5
    assert snapshot.quotas.get(Source.CLAUDE) is None


def test_late_poll_updates_later_frame(polls, monkeypatch):
    from burn import ingest

    taken, answers = polls
    answers.append(fake_reading(3.0))
    release = threading.Event()
    reading = ingest.quota_reading
    monkeypatch.setattr(ingest, "quota_reading", lambda: release.wait(5) and reading())

    async def run():
        tailer = Tailer()
        missed = await tailer.sample(300, settle=0.05)
        release.set()
        return missed, await tailer.sample(300, settle=5.0)

    missed, arrived = asyncio.run(run())
    assert missed.quotas.get(Source.CLAUDE) is None
    assert arrived.quotas.get(Source.CLAUDE).windows[0].used_percent == 3.0
    assert len(taken) == 1, "a missed deadline must not start a second request"


# ------------------------------------------------------- streamed usage, subagents


def test_claude_keeps_the_final_usage_of_a_call_written_as_several_records():
    # Subagent transcripts write the first content block with a partial output
    # count; only the call's last record carries the final usage.
    partial = claude_assistant(message={"usage": {"input_tokens": 2, "output_tokens": 1}})
    final = claude_assistant(message={"usage": {"input_tokens": 2, "output_tokens": 247}})
    (_, call), = _read_claude([partial, final], Carry()).calls
    assert call.usage.output == 247


def test_claude_marks_subagent_requests_as_sidechain():
    (_, call), = _read_claude([claude_assistant(isSidechain=True)], Carry()).calls
    assert call.sidechain
    (_, call), = _read_claude([claude_assistant()], Carry()).calls
    assert not call.sidechain


@pytest.fixture
def trees(monkeypatch, tmp_path):
    """Point the Tailer at an empty Claude tree laid out as Claude Code writes it."""
    from burn import ingest

    root = tmp_path / "claude"
    monkeypatch.setattr(
        ingest, "TREES", tuple((root, s, p) for _, s, p in ingest.TREES if s == Source.CLAUDE)
    )
    return root


def appended(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in records)


def recent(**overrides):
    """A Claude assistant record stamped now, so it falls inside any window."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return claude_assistant(timestamp=stamp, **overrides)


def test_usage_completed_in_a_later_read_replaces_the_partial_one(trees):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    tailer = Tailer(remote=False)
    appended(path, recent(message={"usage": {"output_tokens": 1}}))
    asyncio.run(tailer.sample(60))
    appended(path, recent(message={"usage": {"output_tokens": 247}}))
    (call,) = asyncio.run(tailer.sample(60)).calls
    assert call.usage.output == 247


def test_subagent_transcripts_are_read_into_the_parent_session(trees):
    session = trees / "-proj" / "session-one-two-three"
    appended(session.with_suffix(".jsonl"), recent())
    appended(session / "subagents" / "agent-a1.jsonl",
             recent(requestId="r2", isSidechain=True, message={"id": "m2"}))
    appended(session / "subagents" / "workflows" / "wf_1" / "agent-a2.jsonl",
             recent(requestId="r3", isSidechain=True, message={"id": "m3"}))
    calls = asyncio.run(Tailer(remote=False).sample(60)).calls
    assert len(calls) == 3
    assert {c.session for c in calls} == {"session-one-"}
    assert sum(c.sidechain for c in calls) == 2


def token_count(at, last, total):
    return codex("event_msg", {"type": "token_count", "info": {
        "last_token_usage": last, "total_token_usage": total}}, at=at)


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
    assert len(_read_codex(events, Carry(session="s")).calls) == 2


def test_codex_repeat_split_across_reads_is_still_one_request():
    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}
    carry = Carry(session="s")
    assert len(_read_codex([token_count("2026-11-03T20:51:49Z", usage, usage)], carry).calls) == 1
    assert _read_codex([token_count("2026-11-03T20:51:51Z", usage, usage)], carry).calls == ()


def stamped(seconds_ago):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - seconds_ago))


def test_widening_past_the_retained_span_finds_the_old_calls(trees):
    """Four doublings of "+" reach back past what a narrow window kept."""
    path = trees / "-proj" / "session-one-two-three.jsonl"
    days = 2 * 86400
    used = {"type": "tool_use", "id": "t1", "name": "Bash"}
    result = {"type": "user", "timestamp": stamped(30), "sessionId": "session-one",
              "message": {"content": [{"type": "tool_result", "tool_use_id": "t1"}]}}
    appended(
        path,
        claude_assistant(timestamp=stamped(days), requestId="old", message={"id": "m-old"}),
        recent(message={"content": [used]}),
        result,
    )
    tailer = Tailer(remote=False)
    narrow = asyncio.run(tailer.sample(60))
    assert len(narrow.calls) == 1, "a narrow window forgets the call from two days ago"
    wide = asyncio.run(tailer.sample(4 * 1440))
    assert sorted(c.at for c in wide.calls)[0] < time.time() - days + 60
    assert len(wide.calls) == 2
    assert [t.name for t in wide.tools] == ["Bash"], "a re-read must not count a tool twice"


def test_widening_within_the_retained_span_does_not_re_read(trees, monkeypatch):
    from burn import ingest

    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    tailer = Tailer(remote=False)
    asyncio.run(tailer.sample(300))
    offsets = []
    tail = ingest._tail
    monkeypatch.setattr(ingest, "_tail", lambda p, o: offsets.append(o) or tail(p, o))
    asyncio.run(tailer.sample(600))
    assert offsets and 0 not in offsets


# --------------------------------------------------------------- bounded memory


HOUR = 3600


@pytest.fixture
def clock(monkeypatch):
    """Move the Tailer's clock forward by a number of hours."""
    from burn import ingest

    start = time.time()

    def ahead(hours):
        monkeypatch.setattr(ingest.time, "time", lambda: start + hours * HOUR)

    return ahead


def bash(call_id):
    return recent(message={"content": [{"type": "tool_use", "id": call_id, "name": "Bash"}]})


def bash_result(call_id):
    return {"type": "user", "timestamp": stamped(0), "sessionId": "session-one",
            "message": {"content": [{"type": "tool_result", "tool_use_id": call_id}]}}


def held(tailer):
    return set(tailer._offsets), set(tailer._carry), set(tailer._swept)


def test_a_file_idle_past_the_retained_span_is_forgotten(trees, clock):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("orphan"))
    tailer = Tailer(remote=False)
    asyncio.run(tailer.sample(300))
    assert held(tailer) == ({path}, {path}, {path})
    clock(9)  # Out of the sweep's reach, inside the retained ten hours.
    asyncio.run(tailer.sample(300))
    assert held(tailer) == ({path}, {path}, {path})
    clock(11)
    asyncio.run(tailer.sample(300))
    assert held(tailer) == (set(), set(), set())


def test_a_deleted_file_is_forgotten(trees, clock):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    tailer = Tailer(remote=False)
    asyncio.run(tailer.sample(300))
    path.unlink()
    clock(11)
    asyncio.run(tailer.sample(300))
    assert held(tailer) == (set(), set(), set())


def test_a_backdated_file_with_live_calls_is_not_counted_twice(trees):
    """An old mtime does not prove old records: rsync and cp -p set it freely."""
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("t1"), bash_result("t1"))
    tailer = Tailer(remote=False)
    asyncio.run(tailer.sample(300))
    os.utime(path, (0, 0))
    asyncio.run(tailer.sample(300))
    assert path in tailer._offsets
    appended(path, bash_result("unknown"))
    assert len(asyncio.run(tailer.sample(300)).tools) == 1


def test_a_forgotten_file_that_grows_again_counts_only_what_is_new(trees, clock):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, claude_assistant(timestamp=stamped(0), requestId="old"))
    tailer = Tailer(remote=False)
    asyncio.run(tailer.sample(300))
    clock(11)
    asyncio.run(tailer.sample(300))
    assert path not in tailer._offsets
    appended(path, claude_assistant(timestamp=stamped(-11 * HOUR), requestId="new"))
    os.utime(path, (time.time() + 11 * HOUR,) * 2)
    (call,) = asyncio.run(tailer.sample(300)).calls
    assert call.at > time.time() + 10 * HOUR


def test_unanswered_tool_calls_are_bounded_oldest_first(monkeypatch):
    from burn import ingest

    monkeypatch.setattr(ingest, "MAX_PENDING", 3)
    carry = Carry()
    _read_claude([bash(f"t{n}") for n in range(5)], carry)
    assert list(carry.pending) == ["t2", "t3", "t4"]
    results = [bash_result(f"t{n}") for n in range(5)]
    assert len(_read_claude(results, carry).tools) == 3
    assert carry.pending == {}


def test_malformed_tool_calls_do_not_displace_real_ones(monkeypatch):
    from burn import ingest

    monkeypatch.setattr(ingest, "MAX_PENDING", 1)
    carry = Carry()
    carry.expect("t1", "Bash")
    for call_id, name in ((None, "Bash"), ("t2", None), ("t3", "")):
        carry.expect(call_id, name)
    assert carry.pending == {"t1": "Bash"}


def test_codex_and_antigravity_unanswered_calls_are_bounded(monkeypatch):
    from burn import ingest

    monkeypatch.setattr(ingest, "MAX_PENDING", 3)
    codex_carry, ag_carry = Carry(), Carry()
    _read_codex(
        [codex("response_item", {"type": "function_call", "call_id": n, "name": "exec"})
         for n in range(5)],
        codex_carry,
    )
    assert list(codex_carry.pending) == [2, 3, 4]
    _read_antigravity([ag_plan(1, "a", "b", "c", "d", "e")], ag_carry)
    assert list(ag_carry.queue) == ["c", "d", "e"]


def test_an_idle_tick_reuses_the_sorted_records(trees):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("t1"), bash_result("t1"))
    tailer = Tailer(remote=False)
    first = asyncio.run(tailer.sample(300))
    idle = asyncio.run(tailer.sample(300))
    assert idle.calls is first.calls and idle.tools is first.tools

    # Written later, stamped earlier: a new record must still be sorted in.
    appended(path, claude_assistant(timestamp=stamped(60), requestId="r2"))
    grown = asyncio.run(tailer.sample(300))
    assert len(grown.calls) == 2
    assert [c.at for c in grown.calls] == sorted(c.at for c in grown.calls)


def test_forgetting_a_call_refreshes_the_sorted_records(trees, clock):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    tailer = Tailer(remote=False)
    assert len(asyncio.run(tailer.sample(300)).calls) == 1
    clock(11)
    assert asyncio.run(tailer.sample(300)).calls == ()


def test_sampling_does_not_solve_billing_rates(trees, monkeypatch):
    """`burn verify` needs no rates; solving them here would scan the tree twice."""
    from burn import analysis

    monkeypatch.setattr(analysis, "_solve_rates", lambda: pytest.fail("solved"))
    appended(trees / "-proj" / "session-one-two-three.jsonl", recent())
    assert len(asyncio.run(Tailer(remote=False).sample(60)).calls) == 1


# ------------------------------------------------------------------ antigravity


def ag_step(index, kind, **fields):
    """One Antigravity transcript step."""
    source = "USER_EXPLICIT" if kind == "USER_INPUT" else "MODEL"
    return {"step_index": index, "source": source, "type": kind, "status": "DONE",
            "created_at": "2026-12-11T13:55:55Z", **fields}


def ag_user(index, text):
    return ag_step(index, "USER_INPUT", content=(
        f"<USER_REQUEST>\n{text}\n</USER_REQUEST>\n<ADDITIONAL_METADATA>\ncwd: /x\n"
        "</ADDITIONAL_METADATA>"
    ))


def ag_plan(index, *tools, **fields):
    return ag_step(index, "PLANNER_RESPONSE", **{
        "model": "gemini-4-neon-high", "input_tokens": 2485, "cache_read_tokens": 10050,
        "output_tokens": 246, "thinking": "a summary, not a count",
        "tool_calls": [{"name": name, "args": {}} for name in tools], **fields,
    })


def ag_result(index, content):
    return ag_step(index, "GENERIC", content=content)


def test_antigravity_user_input_loses_its_wrapper():
    carry = Carry(session="conv")
    _read_antigravity([ag_user(0, "audit the PR"), ag_plan(1)], carry)
    assert carry.prompt == "audit the PR"


def test_antigravity_input_without_a_wrapper_drops_its_metadata():
    carry = Carry()
    _read_antigravity(
        [ag_step(0, "USER_INPUT", content="plain ask\n<ADDITIONAL_METADATA>x")], carry
    )
    assert carry.prompt == "plain ask"


def test_antigravity_tokens_map_to_uncached_input_and_cache_reads():
    fragment = _read_antigravity([ag_user(0, "go"), ag_plan(4)], Carry(session="conv"))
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
    fragment = _read_antigravity([ag_plan(1, "read_file", **change)], Carry())
    assert fragment.calls == ()


def test_antigravity_results_match_their_calls_in_order():
    fragment = _read_antigravity(
        [ag_plan(1, "read_file", "run_command"), ag_result(2, "abc"), ag_result(3, "defgh")],
        Carry(session="conv"),
    )
    assert [(t.name, t.size, t.session) for t in fragment.tools] == [
        ("read_file", 3, "conv"), ("run_command", 5, "conv"),
    ]


def test_antigravity_queue_survives_a_split_read():
    carry = Carry()
    _read_antigravity([ag_plan(1, "read_file", "run_command"), ag_result(2, "a")], carry)
    fragment = _read_antigravity([ag_result(3, "bb")], carry)
    assert [(t.name, t.size) for t in fragment.tools] == [("run_command", 2)]


def test_a_new_turn_drops_an_interrupted_turns_calls():
    fragment = _read_antigravity(
        [ag_plan(1, "run_command", "read_file"), ag_result(2, "a"),
         ag_user(3, "stop"), ag_plan(4, "grep_search"), ag_result(5, "bb")],
        Carry(),
    )
    assert [t.name for t in fragment.tools] == ["run_command", "grep_search"]


def test_antigravity_result_without_a_call_is_ignored():
    assert _read_antigravity([ag_result(2, "orphan")], Carry()).tools == ()


@pytest.mark.parametrize("name", ["invoke_subagent", "run_workflow", "swarm"])
def test_antigravity_fanout_tools_mark_the_call(name):
    fragment = _read_antigravity([ag_plan(1, "read_file", name)], Carry(session="c"))
    ((tag, call),) = fragment.calls
    assert tag == "ag|c|1" and call.fanout


def brain_step(**fields):
    """An Antigravity step stamped now, so it falls inside any window."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return {**fields, "created_at": stamp}


@pytest.fixture
def brain(monkeypatch, tmp_path):
    """Point the Tailer at an empty Antigravity tree laid out as agy writes it."""
    from burn import ingest

    root = tmp_path / "brain"
    monkeypatch.setattr(
        ingest, "TREES",
        tuple((root, s, p) for _, s, p in ingest.TREES if s == Source.ANTIGRAVITY),
    )
    return root


def test_antigravity_transcripts_are_read_from_the_full_log(brain):
    logs = brain / "3195d720-9774-4143-b8e3-0468bf3f760c" / ".system_generated" / "logs"
    appended(logs / "transcript_full.jsonl", brain_step(**ag_plan(1, "read_file")),
             brain_step(**ag_result(2, "x" * 9000)))
    # The compact log clips results; reading it as well would double every call.
    appended(logs / "transcript.jsonl", brain_step(**ag_plan(1, "read_file")))
    snapshot = asyncio.run(Tailer(remote=False).sample(60))
    (call,) = snapshot.calls
    assert (call.source, call.session) == (Source.ANTIGRAVITY, "3195d720-977")
    assert [(t.name, t.size) for t in snapshot.tools] == [("read_file", 9000)]


def test_antigravity_steps_read_twice_are_one_call(brain):
    path = brain / "c0ffee00-0000" / ".system_generated" / "logs" / "transcript_full.jsonl"
    tailer = Tailer(remote=False)
    appended(path, brain_step(**ag_plan(1)))
    asyncio.run(tailer.sample(60))
    appended(path, brain_step(**ag_plan(1)), brain_step(**ag_plan(2)))
    assert len(asyncio.run(tailer.sample(60)).calls) == 2


# ------------------------------------------------------------ per-agent quota


@pytest.fixture
def both(monkeypatch):
    """Disable transcript reads and script each remote source's answers."""
    from burn import ingest

    monkeypatch.setattr(ingest, "_transcripts", lambda horizon: [])
    asked = {Source.CLAUDE: [], Source.ANTIGRAVITY: []}

    def scripted(source):
        def poll():
            answers = asked[source]
            answers.append(None)
            return fake_reading(10.0 * len(answers)) if source == Source.CLAUDE else (
                fake_reading(1.0) if len(answers) == 1 else None
            )
        return poll

    monkeypatch.setattr(ingest, "quota_reading", scripted(Source.CLAUDE))
    monkeypatch.setattr(ingest, "ag_reading", scripted(Source.ANTIGRAVITY))
    return asked


def test_each_remote_source_is_polled_and_reported(both):
    snapshot = sampled(Tailer())
    assert list(snapshot.quotas) == [Source.CLAUDE, Source.ANTIGRAVITY]
    assert {source: len(polls) for source, polls in both.items()} == {
        Source.CLAUDE: 1, Source.ANTIGRAVITY: 1,
    }


def test_one_sources_failure_keeps_its_own_last_reading(both, monkeypatch):
    from burn import ingest

    monkeypatch.setattr(ingest, "QUOTA_TTL", 0.0)
    snapshot = sampled(Tailer(), times=2)
    assert snapshot.quotas[Source.CLAUDE].windows[0].used_percent == 20.0
    assert snapshot.quotas[Source.ANTIGRAVITY].windows[0].used_percent == 1.0


def test_no_remote_polls_neither_source(both):
    assert sampled(Tailer(remote=False)).quotas == {}
    assert both == {Source.CLAUDE: [], Source.ANTIGRAVITY: []}


def test_cached_shapes_draw_before_the_first_answer(monkeypatch):
    from burn import ingest

    monkeypatch.setattr(ingest, "_transcripts", lambda horizon: [])
    release = threading.Event()
    monkeypatch.setattr(ingest, "quota_reading", lambda: release.wait(5) and None)
    monkeypatch.setattr(ingest, "ag_reading", lambda: release.wait(5) and None)
    monkeypatch.setattr(ingest, "quota_shape", lambda: fake_reading(4.0))
    monkeypatch.setattr(ingest, "ag_shape", lambda: fake_reading(5.0))

    async def run():
        snapshot = await Tailer().sample(300, settle=0.01)
        release.set()
        return snapshot

    snapshot = asyncio.run(run())
    assert snapshot.quotas[Source.CLAUDE].windows[0].used_percent == 4.0
    assert snapshot.quotas[Source.ANTIGRAVITY].windows[0].used_percent == 5.0


def test_settle_waits_for_every_source(monkeypatch):
    from burn import ingest

    monkeypatch.setattr(ingest, "_transcripts", lambda horizon: [])
    monkeypatch.setattr(ingest, "quota_reading", lambda: fake_reading(1.0))
    monkeypatch.setattr(ingest, "ag_reading", lambda: time.sleep(0.2) or fake_reading(2.0))
    assert set(sampled(Tailer()).quotas) == {Source.CLAUDE, Source.ANTIGRAVITY}


def test_close_cancels_every_poll(monkeypatch):
    from burn import ingest

    monkeypatch.setattr(ingest, "_transcripts", lambda horizon: [])
    release = threading.Event()
    monkeypatch.setattr(ingest, "quota_reading", lambda: release.wait(5))
    monkeypatch.setattr(ingest, "ag_reading", lambda: release.wait(5))

    async def run():
        tailer = Tailer()
        await tailer.sample(300)
        polling = list(tailer._polling.values())
        tailer.close()
        await asyncio.sleep(0)
        release.set()
        return polling, tailer._polling

    polling, left = asyncio.run(run())
    assert len(polling) == 2 and all(task.cancelled() for task in polling)
    assert left == {}


def test_codex_limits_become_its_quota_reading(monkeypatch, tmp_path):
    from burn import ingest

    root = tmp_path / "codex"
    monkeypatch.setattr(ingest, "TREES", ((root, Source.CODEX, "*/*/*/rollout-*.jsonl"),))
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    appended(
        root / "2026" / "12" / "11" / "rollout-x.jsonl",
        codex("event_msg", {"type": "token_count", "rate_limits": {
            "primary": {"used_percent": 3.0, "window_minutes": 300, "resets_at": 1789797000},
        }}, at=stamp),
    )
    reading = asyncio.run(Tailer(remote=False).sample(60)).quotas[Source.CODEX]
    assert [(w.name, w.used_percent, w.resets_at) for w in reading.windows] == [
        ("5h00m", 3.0, 1789797000)
    ]
    assert not reading.pending and abs(reading.at - time.time()) < 5
