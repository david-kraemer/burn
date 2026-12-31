"""Tailing transcripts as they grow, and holding what they say."""

import copy
import json
import os
import time

import pytest

from burn.agents import AntigravityHarness, ClaudeHarness, CodexHarness
from burn.background import run_detached
from burn.model import Quota, Reading, Source
from burn.store import MemoryStore, StoredData
from transcripts import (
    ag_plan,
    ag_result,
    appended,
    bash,
    bash_result,
    brain_step,
    claude_assistant,
    codex,
    recent,
    stamped,
)


@pytest.fixture
def trees(monkeypatch, tmp_path):
    """Point every new store at an empty Claude tree."""
    monkeypatch.setattr("burn.store.HARNESSES", (ClaudeHarness(tmp_path / "claude"),))
    return tmp_path / "claude"


def test_usage_completed_in_a_later_read_replaces_the_partial_one(trees):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    store = MemoryStore()
    appended(path, recent(message={"usage": {"output_tokens": 1}}))
    store.sync(60)
    appended(path, recent(message={"usage": {"output_tokens": 247}}))
    (call,) = store.sync(60).calls
    assert call.usage.output == 247


def test_subagent_transcripts_are_read_into_the_parent_session(trees):
    session = trees / "-proj" / "session-one-two-three"
    appended(session.with_suffix(".jsonl"), recent())
    appended(session / "subagents" / "agent-a1.jsonl",
             recent(requestId="r2", isSidechain=True, message={"id": "m2"}))
    appended(session / "subagents" / "workflows" / "wf_1" / "agent-a2.jsonl",
             recent(requestId="r3", isSidechain=True, message={"id": "m3"}))
    calls = MemoryStore().sync(60).calls
    assert len(calls) == 3
    assert {c.session for c in calls} == {"session-one-"}
    assert sum(c.sidechain for c in calls) == 2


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
    store = MemoryStore()
    narrow = store.sync(60)
    assert len(narrow.calls) == 1, "a narrow window forgets the call from two days ago"
    wide = store.sync(4 * 1440)
    assert sorted(c.at for c in wide.calls)[0] < time.time() - days + 60
    assert len(wide.calls) == 2
    assert [t.name for t in wide.tools] == ["Bash"], "a re-read must not count a tool twice"


def test_widening_within_the_retained_span_does_not_re_read(trees):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    store = MemoryStore()
    calls = store.sync(300).calls
    assert store.sync(600).calls is calls


def test_a_line_is_read_once_it_is_whole(trees):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    line = json.dumps(recent(requestId="r2")) + "\n"
    appended(path, recent(requestId="r1"))
    with path.open("a") as handle:
        handle.write(line[:40])
    store = MemoryStore()
    assert len(store.sync(300).calls) == 1
    with path.open("a") as handle:
        handle.write(line[40:])
    assert len(store.sync(300).calls) == 2


def test_a_separator_inside_a_string_does_not_end_a_line(trees):
    """JSON allows U+2028 in a string. str.splitlines() would break the record there."""
    path = trees / "-proj" / "session-one-two-three.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(recent(cwd="/x/a\u2028b"), ensure_ascii=False) + "\n")
    (call,) = MemoryStore().sync(300).calls
    assert call.project == "a\u2028b"


def test_a_file_that_goes_away_during_the_sweep_is_skipped(tmp_path, monkeypatch):
    here, gone = tmp_path / "-proj" / "here.jsonl", tmp_path / "-proj" / "gone.jsonl"
    appended(here, recent())
    harness = ClaudeHarness(tmp_path)
    monkeypatch.setattr(ClaudeHarness, "discover", lambda self, horizon: [gone, here])
    assert len(MemoryStore([harness]).sync(300).calls) == 1


# --------------------------------------------------------------- bounded memory


HOUR = 3600


@pytest.fixture
def clock(monkeypatch):
    """Move the clock forward by a number of hours."""
    start = time.time()

    def ahead(hours):
        monkeypatch.setattr(time, "time", lambda: start + hours * HOUR)

    return ahead


@pytest.fixture
def starts(monkeypatch):
    """List each file a store starts to read, or starts over."""
    started, seed = [], ClaudeHarness.seed
    monkeypatch.setattr(
        ClaudeHarness, "seed", lambda self, path: started.append(path) or seed(self, path)
    )
    return started


def touched(path):
    """Write to a file at the pretended time."""
    appended(path, {"type": "noise"})
    os.utime(path, (time.time(), time.time()))


def test_a_file_idle_within_the_retained_span_is_remembered(trees, clock, starts):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    store = MemoryStore()
    store.sync(300)
    clock(9)  # Out of the sweep's reach, inside the retained ten hours.
    store.sync(300)
    touched(path)
    store.sync(300)
    assert starts == [path]


def test_a_file_that_keeps_growing_is_never_started_over(trees, clock, starts):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    store = MemoryStore()
    for hours in range(0, 24, 4):
        clock(hours)
        touched(path)
        store.sync(300)
    assert starts == [path]


def test_a_file_idle_past_the_retained_span_is_forgotten(trees, clock, starts):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    store = MemoryStore()
    store.sync(300)
    clock(11)
    store.sync(300)
    touched(path)
    assert store.sync(300).calls == ()
    assert starts == [path, path]


def test_a_deleted_file_is_forgotten(trees, clock, starts):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    store = MemoryStore()
    store.sync(300)
    path.unlink()
    clock(11)
    assert store.sync(300).calls == ()
    touched(path)
    store.sync(300)
    assert starts == [path, path]


def test_a_backdated_file_with_live_calls_is_not_counted_twice(trees, starts):
    """An old mtime does not prove old records: rsync and cp -p set it freely."""
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("t1"), bash_result("t1"))
    store = MemoryStore()
    store.sync(300)
    os.utime(path, (0, 0))
    store.sync(300)
    appended(path, bash_result("unknown"))
    assert len(store.sync(300).tools) == 1
    assert starts == [path]


def test_a_forgotten_file_that_grows_again_counts_only_what_is_new(trees, clock, starts):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, claude_assistant(timestamp=stamped(0), requestId="old"))
    store = MemoryStore()
    store.sync(300)
    clock(11)
    store.sync(300)
    appended(path, claude_assistant(timestamp=stamped(0), requestId="new"))
    os.utime(path, (time.time(), time.time()))
    (call,) = store.sync(300).calls
    assert call.at > time.time() - HOUR
    assert starts == [path, path]


def test_an_idle_tick_reuses_the_sorted_records(trees):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("t1"), bash_result("t1"))
    store = MemoryStore()
    first = store.sync(300)
    idle = store.sync(300)
    assert idle.calls is first.calls and idle.tools is first.tools

    # Written later, stamped earlier: a new record must still be sorted in.
    appended(path, claude_assistant(timestamp=stamped(60), requestId="r2"))
    grown = store.sync(300)
    assert len(grown.calls) == 2
    assert [c.at for c in grown.calls] == sorted(c.at for c in grown.calls)


def test_forgetting_a_call_refreshes_the_sorted_records(trees, clock):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    store = MemoryStore()
    assert len(store.sync(300).calls) == 1
    clock(11)
    assert store.sync(300).calls == ()


def test_sampling_does_not_solve_billing_rates(trees, monkeypatch):
    """`burn verify` needs no rates; solving them here would scan the tree twice."""
    from burn import analysis

    monkeypatch.setattr(analysis, "_solve_rates", lambda: pytest.fail("solved"))
    appended(trees / "-proj" / "session-one-two-three.jsonl", recent())
    assert len(MemoryStore().sync(60).calls) == 1


@pytest.fixture
def brain(monkeypatch, tmp_path):
    """Point every new store at an empty Antigravity tree laid out as agy writes it."""
    monkeypatch.setattr("burn.store.HARNESSES", (AntigravityHarness(tmp_path / "brain"),))
    return tmp_path / "brain"


def test_antigravity_transcripts_are_read_from_the_full_log(brain):
    logs = brain / "3195d720-9774-4143-b8e3-0468bf3f760c" / ".system_generated" / "logs"
    appended(logs / "transcript_full.jsonl", brain_step(**ag_plan(1, "read_file")),
             brain_step(**ag_result(2, "x" * 9000)))
    # The compact log clips results; reading it as well would double every call.
    appended(logs / "transcript.jsonl", brain_step(**ag_plan(1, "read_file")))
    snapshot = MemoryStore().sync(60)
    (call,) = snapshot.calls
    assert (call.source, call.session) == (Source.ANTIGRAVITY, "3195d720-977")
    assert [(t.name, t.size) for t in snapshot.tools] == [("read_file", 9000)]


def test_antigravity_steps_read_twice_are_one_call(brain):
    path = brain / "c0ffee00-0000" / ".system_generated" / "logs" / "transcript_full.jsonl"
    store = MemoryStore()
    appended(path, brain_step(**ag_plan(1)))
    store.sync(60)
    appended(path, brain_step(**ag_plan(1)), brain_step(**ag_plan(2)))
    assert len(store.sync(60).calls) == 2


def test_codex_limits_become_its_quota_reading(tmp_path):
    root = tmp_path / "codex"
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    appended(
        root / "2026" / "12" / "11" / "rollout-x.jsonl",
        codex("event_msg", {"type": "token_count", "rate_limits": {
            "primary": {"used_percent": 3.0, "window_minutes": 300, "resets_at": 1789797000},
        }}, at=stamp),
    )
    stored = MemoryStore([CodexHarness(root)]).sync(60)
    reading = stored.inline_quotas[Source.CODEX]
    assert stored.snapshot().quotas == {Source.CODEX: reading}
    assert [(w.name, w.used_percent, w.resets_at) for w in reading.windows] == [
        ("5h00m", 3.0, 1789797000)
    ]
    assert not reading.pending and abs(reading.at - time.time()) < 5


def test_the_newest_codex_limits_win_whatever_order_files_are_read_in(tmp_path):
    def limits(used, seconds_ago):
        return codex("event_msg", {"type": "token_count", "rate_limits": {
            "primary": {"used_percent": used, "window_minutes": 300}}}, at=stamped(seconds_ago))

    store = MemoryStore([CodexHarness(tmp_path)])
    day = tmp_path / "2026" / "12" / "11"
    appended(day / "rollout-a.jsonl", limits(9.0, 10))
    appended(day / "rollout-b.jsonl", limits(4.0, 500))
    assert store.sync(60).inline_quotas[Source.CODEX].windows[0].used_percent == 9.0
    appended(day / "rollout-b.jsonl", limits(5.0, 400))
    assert store.sync(60).inline_quotas[Source.CODEX].windows[0].used_percent == 9.0


def test_stored_data_cannot_be_changed():
    given = {Source.CODEX: Reading(at=1.0)}
    stored = StoredData(at=5.0, inline_quotas=given)
    given.clear()
    assert list(stored.inline_quotas) == [Source.CODEX]
    with pytest.raises(TypeError):
        stored.inline_quotas[Source.CLAUDE] = Reading(at=2.0)


def test_a_snapshot_lists_quotas_in_agent_order():
    inline, account = Reading(at=1.0, windows=(Quota("5h", "session", 1.0),)), Reading(at=2.0)
    stored = StoredData(at=5.0, inline_quotas={Source.CODEX: inline})
    drawn = stored.snapshot({Source.ANTIGRAVITY: account, Source.CLAUDE: account})
    assert list(drawn.quotas) == [Source.CLAUDE, Source.CODEX, Source.ANTIGRAVITY]
    assert drawn.at == 5.0


# ------------------------------------------------------------- repeated reads


def test_what_a_sync_returned_does_not_change(trees):
    """One thread may still draw it while another runs the next sync."""
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("t1"), bash_result("t1"))
    store = MemoryStore()
    first = store.sync(300)
    before = copy.deepcopy((first.calls, first.tools, dict(first.inline_quotas)))
    appended(path, bash("t2"), bash_result("t2"), recent(requestId="r9"))
    assert len(store.sync(300).tools) == 2
    assert (first.calls, first.tools, dict(first.inline_quotas)) == before


def test_syncs_may_move_between_threads(trees):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("t1"))
    store = MemoryStore()
    store.sync(300)
    appended(path, bash_result("t1"))
    assert [t.name for t in run_detached(lambda: store.sync(300)).result(10).tools] == ["Bash"]


def test_a_rewritten_file_starts_over_with_a_fresh_carry(trees):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    prompt = {"type": "user", "message": {"content": "the old conversation " * 20}}
    appended(path, prompt, recent(requestId="r1"))
    store = MemoryStore()
    (call,) = store.sync(300).calls
    assert call.prompt.startswith("the old")
    path.write_text(json.dumps(recent(requestId="r2")) + "\n")
    prompts = {c.prompt for c in store.sync(300).calls}
    assert "" in prompts, "the old prompt must not reach the new content"


def test_a_file_caught_half_rewritten_starts_over(trees):
    """Its first line is not whole yet. By the next read it can be longer than it was."""
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, {"type": "user", "message": {"content": "the old conversation"}})
    store = MemoryStore()
    store.sync(300)
    line = json.dumps(recent())
    path.write_text(line[:20])
    assert store.sync(300).calls == ()
    path.write_text(line + "\n")
    (call,) = store.sync(300).calls
    assert call.prompt == ""
