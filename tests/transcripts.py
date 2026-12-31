"""Transcript records as each agent writes them."""

import json
import pathlib
import time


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


def codex(kind, payload, at="2026-09-11T12:00:00Z"):
    return {"type": kind, "timestamp": at, "payload": payload}


def appended(path, *records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.writelines(json.dumps(r) + "\n" for r in records)


def recent(**overrides):
    """A Claude assistant record stamped now, so it falls inside any window."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return claude_assistant(timestamp=stamp, **overrides)


def token_count(at, last, total):
    return codex("event_msg", {"type": "token_count", "info": {
        "last_token_usage": last, "total_token_usage": total}}, at=at)


def stamped(seconds_ago):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - seconds_ago))


def bash(call_id):
    return recent(message={"content": [{"type": "tool_use", "id": call_id, "name": "Bash"}]})


def bash_result(call_id):
    return {"type": "user", "timestamp": stamped(0), "sessionId": "session-one",
            "message": {"content": [{"type": "tool_result", "tool_use_id": call_id}]}}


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


def brain_step(**fields):
    """An Antigravity step stamped now, so it falls inside any window."""
    stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return {**fields, "created_at": stamp}


def seeded(harness, session="s"):
    """What a harness remembers at the start of a session's file."""
    return harness.seed(pathlib.Path(session) / "a" / "b" / f"{session}.jsonl")


def parsed(harness, records, carry=None):
    """The fragment a harness makes of some records, written as lines."""
    lines = [json.dumps(record) for record in records]
    return harness.parse(lines, seeded(harness) if carry is None else carry)
