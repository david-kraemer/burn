"""Tailing transcripts as they grow, and holding what they say."""

import copy
import json
import os
import threading
import time

import pytest

from burn.adapters.antigravity import AntigravityHarness
from burn.adapters.claude import ClaudeHarness
from burn.adapters.codex import CodexHarness
from burn.model import Quota, Reading, Source
from burn.store import MemoryStore, StoredData, _tail, read_batch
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


def test_tail_returns_only_whole_lines_and_resumes_where_it_stopped(tmp_path):
    path = tmp_path / "t.jsonl"
    path.write_text("one\ntwo\npar")
    lines, offset = _tail(path, 0)
    assert lines == ["one", "two"]

    path.write_text("one\ntwo\npartial\n")
    lines, offset = _tail(path, offset)
    assert lines == ["partial"]

    assert _tail(path, offset) == ([], offset)




def test_tail_of_a_missing_file_is_silent(tmp_path):
    assert _tail(tmp_path / "gone.jsonl", 0) == ([], 0)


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


def test_widening_within_the_retained_span_does_not_re_read(trees, monkeypatch):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    store = MemoryStore()
    store.sync(300)
    offsets = []
    monkeypatch.setattr("burn.store._tail", lambda p, o: offsets.append(o) or _tail(p, o))
    store.sync(600)
    assert offsets and 0 not in offsets


# --------------------------------------------------------------- bounded memory


HOUR = 3600


@pytest.fixture
def clock(monkeypatch):
    """Move the clock forward by a number of hours."""
    start = time.time()

    def ahead(hours):
        monkeypatch.setattr(time, "time", lambda: start + hours * HOUR)

    return ahead


def held(store):
    return set(store._cursors), set(store._swept)


def test_a_file_idle_past_the_retained_span_is_forgotten(trees, clock):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("orphan"))
    store = MemoryStore()
    store.sync(300)
    assert held(store) == ({path}, {path})
    clock(9)  # Out of the sweep's reach, inside the retained ten hours.
    store.sync(300)
    assert held(store) == ({path}, {path})
    clock(11)
    store.sync(300)
    assert held(store) == (set(), set())


def test_a_deleted_file_is_forgotten(trees, clock):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, recent())
    store = MemoryStore()
    store.sync(300)
    path.unlink()
    clock(11)
    store.sync(300)
    assert held(store) == (set(), set())


def test_a_backdated_file_with_live_calls_is_not_counted_twice(trees):
    """An old mtime does not prove old records: rsync and cp -p set it freely."""
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("t1"), bash_result("t1"))
    store = MemoryStore()
    store.sync(300)
    os.utime(path, (0, 0))
    store.sync(300)
    assert path in store._cursors
    appended(path, bash_result("unknown"))
    assert len(store.sync(300).tools) == 1


def test_a_forgotten_file_that_grows_again_counts_only_what_is_new(trees, clock):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, claude_assistant(timestamp=stamped(0), requestId="old"))
    store = MemoryStore()
    store.sync(300)
    clock(11)
    store.sync(300)
    assert path not in store._cursors
    appended(path, claude_assistant(timestamp=stamped(-11 * HOUR), requestId="new"))
    os.utime(path, (time.time() + 11 * HOUR,) * 2)
    (call,) = store.sync(300).calls
    assert call.at > time.time() + 10 * HOUR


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


def test_a_snapshot_lists_quotas_in_agent_order():
    inline, account = Reading(at=1.0, windows=(Quota("5h", "session", 1.0),)), Reading(at=2.0)
    stored = StoredData(at=5.0, inline_quotas={Source.CODEX: inline})
    drawn = stored.snapshot({Source.ANTIGRAVITY: account, Source.CLAUDE: account})
    assert list(drawn.quotas) == [Source.CLAUDE, Source.CODEX, Source.ANTIGRAVITY]
    assert drawn.at == 5.0


# --------------------------------------------------------- plan, read, and apply


def state(store):
    """Everything a store holds, copied."""
    held = {k: v for k, v in vars(store).items() if k != "_harnesses"}
    return copy.deepcopy(held)


def test_reading_changes_nothing_until_it_is_applied(trees):
    """The reader may be another thread, or abandoned when the user quits."""
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, bash("t1"))
    store = MemoryStore()
    store.sync(300)
    before = state(store)
    appended(path, bash_result("t1"), bash("t2"))
    plan = store.plan_read(300)
    first, second = read_batch(plan), read_batch(plan)
    assert state(store) == before
    assert first == second, "a plan reads the same however often it is carried out"
    assert plan.cursors[path].carry.pending == {"t1": "Bash"}, "the plan's own state is intact"
    assert [t.name for t in store.apply(first).tools] == ["Bash"]
    assert store._cursors[path].carry.pending == {"t2": "Bash"}


def test_a_read_on_another_thread_can_race_with_the_owner(trees):
    """The reader has no reference to the store, so nothing the owner does reaches it."""
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, *(recent(requestId=f"r{n}") for n in range(200)))
    store = MemoryStore()
    plan = store.plan_read(300)
    found = []
    reader = threading.Thread(target=lambda: found.append(read_batch(plan)))
    reader.start()
    owned = store.sync(300)
    reader.join(10)
    assert len(owned.calls) == 200
    with pytest.raises(ValueError, match="another batch"):
        store.apply(found[0])


def test_a_batch_cannot_be_applied_twice(trees):
    """Its tool results would be counted twice."""
    appended(trees / "-proj" / "s.jsonl", bash("t1"), bash_result("t1"))
    store = MemoryStore()
    batch = read_batch(store.plan_read(300))
    assert len(store.apply(batch).tools) == 1
    with pytest.raises(ValueError):
        store.apply(batch)
    assert len(store.sync(300).tools) == 1


def test_planning_a_wider_read_keeps_what_is_held_until_it_lands(trees):
    path = trees / "-proj" / "session-one-two-three.jsonl"
    appended(path, claude_assistant(timestamp=stamped(2 * 86400), requestId="old"), recent())
    store = MemoryStore()
    store.sync(60)
    plan = store.plan_read(4 * 1440)
    assert plan.rewind and plan.cursors == {}
    assert path in store._cursors and len(store._calls) == 1
    assert len(store.apply(read_batch(plan)).calls) == 2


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
