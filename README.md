# burn

`burn` is a terminal user interface (TUI) for monitoring token use in Claude
Code, Codex, and Google Antigravity (`agy`).

It reads the JSONL transcript files these tools write. It does not
instrument any of them.

Claude Code does not save quota data in transcript files. `burn` gets this data
from Anthropic, with Claude Code's own OAuth token. This is the account data
shown by `/usage`. `burn` reads the token and never writes or refreshes it. It
uses the first unexpired token from:

1. The file named by `BURN_CLAUDE_CREDENTIALS`, in the format of
   `.credentials.json`. If this is set, `burn` looks nowhere else.
2. On macOS, the login keychain.
3. `$CLAUDE_CONFIG_DIR/.credentials.json`, or `~/.claude/.credentials.json` if
   `CLAUDE_CONFIG_DIR` is not set.

Use `--no-remote` to read local files only. In this mode, the five-hour meter
estimates weighted tokens. Use `--limit` to set the allowance for this
estimate.

Antigravity does not save quota data in its transcripts either. `burn` runs
`agy usage --json` and `agy -p /credits --output-format json`, together, at
most every two minutes. Neither command spends tokens. If `agy` is not on the
`PATH`, `burn` skips them. `--no-remote` skips them too.

## Install

Install the command with `uv`:

```sh
uv tool install --editable .
```

Use `--editable` while developing `burn`. Omit it to install a snapshot.

## Use

Run `burn` without a subcommand to open the live monitor.

```text
burn
burn tools
burn turns
burn session <session-id-prefix> [<session-id-prefix> ...]
burn cost
burn waste
burn verify
```

The views have these purposes:

| Command | Purpose |
| --- | --- |
| `burn` | Show token use by session. |
| `burn tools` | Show context growth by tool. |
| `burn turns` | Show the most expensive prompts. |
| `burn session <id> [<id> ...]` | Show one or more sessions in detail. |
| `burn cost` | Estimate spend by model and project. |
| `burn waste` | Show cache tokens recreated after idle periods. |
| `burn verify` | Compare observed Claude tokens with Claude totals. |

Common options:

```text
--window <minutes>    History window. The default is 300 minutes.
--source cc|cx|ag     Show Claude Code, Codex, or Antigravity only.
--project <name>      Show one project only, by exact name.
--sort <column>       Select the initial sort column.
--top <number>        Limit rows in detail views. The default is 15.
--interval <seconds>  Refresh interval for the live view. The default is 2.
--limit <tokens>      Set the local weighted-token allowance.
--no-remote           Read local transcripts. Skip the quota request.
--cached              Show the last quota data saved. Request none.
--settle <seconds>    With --json, --once or --plain: the longest to wait for quota data.
--once                Print one live-view frame and exit.
--plain               Print ASCII text without colour.
--json                Print the view as one JSON document. See "Programmatic use".
--follow              With --json, live view only: a document per line every --interval.
```

For example:

```sh
burn --window 60 --source cx
burn tools --window 1440 --top 20
burn --once
```

`--project` works with every detail view except `verify`, and with the live
view's `--json`; on the live screen, press `/` instead. A session can move
between projects. `turns`, `cost` and the session rows count only the
requests made in the project. `tools`, `session` and `waste` keep the whole
of each session that ran in it, because they compare each request with the
one before.

Every `burn` process saves the quota data it gets under `~/.cache/burn`, for all
of them to use. `--cached` shows what is there and makes no request, on the live
screen and with `--follow` as well, where it picks up what other processes save.
A command that prints one frame or document otherwise waits for the requests it
makes, about ten seconds at most. `--settle` sets another limit. With
`--settle 0` it does not wait, and can exit before an answer is saved. With
`--follow`, only the first document waits.

When standard output is not a terminal, every view prints plain ASCII text
with no colour codes, no block characters, and no trailing blanks, and the
live view prints one frame instead of taking over the screen. `--plain` asks
for the same output on a terminal. Block characters map one for one to ASCII
(`█` to `#`, `·` to `-`, sparkline levels to `_.:~=+*#`), so columns stay
aligned.

Times are always dated, on a 24-hour local clock. Quota resets show the
zone and the time left, for example `Thu Nov 19 05:59 EST  in  3d04h`;
`burn turns` shows when each turn started, for example `Sat Nov 14 23:50`.

## Live-view controls

| Key | Action |
| --- | --- |
| `↑` `↓`, `j` `k` | Move through the sessions. |
| `Enter` | Open or close the selected session. |
| `t` | Switch the detail pane between tools and turns. |
| `s`, `S` | Change the sort column. |
| `r` | Reverse the sort order. |
| `/` | Filter by session, project, model, or agent. Press `Enter` to accept. |
| `a` | Cycle through all agents, Claude Code, Codex, and Antigravity. |
| `+`, `-` | Increase or decrease the time window. |
| `Space` | Pause or resume sampling. |
| `c` | Clear the filter, selection, and agent filter. |
| `h`, `?` | Show the key reference. |
| `q` | Quit. |

## Data sources

`burn` reads these files:

| Agent | Transcript location | Usage record |
| --- | --- | --- |
| Claude Code | `~/.claude/projects/*/*.jsonl` | `assistant` records and `message.usage` |
| Claude Code subagents | `~/.claude/projects/*/<session>/subagents/**/*.jsonl` | the same |
| Codex | `~/.codex/sessions/Y/M/D/rollout-*.jsonl` | `event_msg` records and `token_count` |
| Antigravity | `~/.gemini/antigravity-cli/brain/<conversation>/.system_generated/logs/transcript_full.jsonl` | `PLANNER_RESPONSE` steps |

The program normalizes every format into one call record. It reads new data
on each refresh and tracks the last byte read from each transcript.

Claude Code can write several records for one API call. `burn` merges records
with the same message and request identifiers so that it does not count the
same usage more than once. The last record carries the final usage; earlier
ones in subagent transcripts carry a partial output count.

Subagent records carry the parent's session ID, so their usage joins the
parent session's row. The row's `CTX` and model come from the main thread.

Codex can repeat a `token_count` event without new usage. `burn` counts an
event only when the running total changes.

Antigravity writes a compact `transcript.jsonl` beside `transcript_full.jsonl`.
The compact file clips tool outputs near 4 KB, so `burn` reads the full one.
Its tool results carry no call ID: each `GENERIC` step answers the next
unanswered tool call of the preceding `PLANNER_RESPONSE`, in order. Its
transcripts record no working directory, so its project shows as `?`. Its
session ID is the name of the conversation directory.

Codex and Antigravity subagents have sessions of their own. Codex names the
parent in `session_meta`; an Antigravity subagent's transcript opens with a
message from it. `burn` reports it as `parent_session_id`.

Tables shorten session IDs to 12 characters. `burn session` and `--json` give
the whole ID, and accept any prefix of it.

## Token weight

The monitor reports `WEIGHT`, which expresses usage in input-token equivalents.
It applies these relative weights:

| Token type | Weight |
| --- | ---: |
| Input | 1.0 |
| Cache write, five-minute | 1.25 |
| Cache write, one-hour | 2.0 |
| Cache read | 0.1 |
| Output | 5.0 |

This measure reflects the tool's relative token prices. It is not a
provider invoice.

`burn tools` reports two related values:

- `ADDED` is context growth associated with a tool result.
- `CARRIED` is the later cost of reading that context again.

## Cost estimates

Claude Code records cost data when a session closes. `burn cost` uses
sessions whose observed tokens reconcile with that data to calculate an
effective rate for each model. These rates price Claude Code's calls only.

Codex and Antigravity transcripts contain token counts but no cost. `burn`
estimates their cost, and that of Claude models with no solved rate yet, from
the list prices in `src/burn/catalog.py`. A list price is not what a subscription
charges, and it leaves out the higher price some models set for long prompts.
A model with no known price shows `·`, or null in JSON, and adds nothing to a
total.

The Claude meter uses reported quota data if available. Values older than 15
minutes are hidden but their rows are kept, and the first row says how old
they are (`as of 14m ago`). If remote quota data is not available, it uses a
five-hour estimate. Use `--limit` to set the weighted-token allowance:

```sh
burn --limit 40e6
```

The value is a five-hour weighted-token allowance. The Codex meter uses the
percentages recorded by Codex.

The Antigravity meters show the Gemini model group's windows. Other model
groups (Claude and GPT) appear once they record use. Its credit balance has no
cap, so `Gemini cred` shows the balance with no bar.

## Limits

The transcript is not a complete billing record.

Claude Code can bill background work absent from its transcripts. `burn
verify` shows the difference between observed and Claude's recorded totals,
counting subagent transcripts toward the session that started them.

Codex token totals are read from its `token_count` records. Its costs are
estimates at list price.

## Programmatic use

`burn --json` prints one JSON document and exits. `burn --json --follow`
prints one compact document per line (JSON Lines) every `--interval` seconds,
flushing after each. It reads transcripts incrementally and exits quietly on
Ctrl-C or when the reader closes the pipe. `--window`, `--source`, `--sort`,
`--project`, `--no-remote`, `--cached` and `--settle` apply to both.

```sh
burn --json --window 60 | jq '.sessions[] | {session, weight}'
burn --json --follow --interval 5 --no-remote | jq -c "{at, sessions: (.sessions | length)}"
```

Every other command takes `--json` too, and prints one report document (see
"Report documents"). `--follow` does not apply to them. They never request
quota.

```sh
burn tools --json --window 1440 | jq '.tools[] | {name, carried}'
burn session 01a2cc27 7f3e --json | jq '.matched, .totals.weight'
burn verify --json | jq .summary
```

`burn session --json` with no ID, or a blank one, is an error (exit status
2). An ID that matches nothing is not: its entry in `matched` is empty.

Python programs can import the same data from the `burn` package. Public
functions carry the `burn_` prefix and live at the top level; records keep
their class names (`burn.Snapshot`, `burn.Query`, …). Submodules are
implementation detail. `import burn` does not load the
terminal interface (see "Package layout").

```python
import burn

doc = burn.burn_latest(window=60)                    # one document

for doc in burn.burn_documents(window=60, interval=5):   # until you stop
    ...

query = burn.Query(window=1440, project="burn", top=5)
tools = burn.burn_tools(query)                       # one report
pair = burn.burn_session(["01a2cc27", "7f3e"], query)
```

Every function is synchronous. From an event loop, call it in a thread, such as
with `asyncio.to_thread(burn.burn_latest)`.

`burn.Query` says which data to report: `window` (minutes), `source`,
`sessions` (IDs or prefixes), `project`, `needle` (a substring, as `/` in the
live view), `sort` and `reverse` (session rows only), and `top` (the longest
a report's lists may be; session rows are never cut).

| Function | Returns |
| --- | --- |
| `burn_latest(window=300, *, source=None, project=None, sessions=(), sort="weight", remote=True, cached=False, settle=None)` | One document. Waits up to `settle` seconds for quota data, or about ten. |
| `burn_documents(window=300, *, interval=2.0, source=None, project=None, sessions=(), sort="weight", remote=True, cached=False, settle=None)` | A generator of documents. Only the first waits for quota data. |
| `burn_document(snapshot, query)` | The document for a `Snapshot` and `Query`. |
| `burn_tools(query=None)`, `burn_turns`, `burn_cost`, `burn_waste` | One report document, read from the transcripts. |
| `burn_session(targets, query=None)` | The report on the sessions with the given IDs or prefixes. |
| `burn_verify()` | The report on every closed Claude session. |
| `burn_tools_document(snapshot, query)`, `burn_turns_document`, `burn_cost_document`, `burn_waste_document` | The same reports from a `Snapshot` already read. |
| `burn_session_document(snapshot, targets, query=None)` | The same, for sessions. |
| `burn_verify_document(found, at)` | The same, from `Reconciliation` records. |
| `burn_model_spec(model)` | A model's `ModelSpec`: context window and list price. None if it has no known price. |

`remote`, `cached` and `settle` are the command's `--no-remote`, `--cached` and
`--settle`. A combination that makes no sense, or a negative `settle`, raises
`ValueError`.

To build several reports from one read, take one snapshot with
`burn.MemoryStore().sync(window).snapshot()` and call the `_document` functions.
It must reach back at least as far as the query's window. Keep the store, and
its next `sync` reads only what the transcripts have gained.

### Snapshot document

Fields may be added. Existing fields keep their names and meanings. `schema`
changes only when a field is removed or redefined. Times are Unix epoch
seconds. Percentages run from 0 to 100.

| Field | Type | Meaning |
| --- | --- | --- |
| `schema` | int | Document version, currently 3. |
| `at` | float | Sample time. |
| `window_minutes` | int | History window of `sessions`. |
| `source` | string or null | Agent filter: `"cc"`, `"cx"`, `"ag"`, or null for all. |
| `quotas` | object | Quota data by agent key. An agent with no data has no key. Not narrowed by `source`. |
| `quotas.*.at` | float | When the values were fetched (Codex: when it recorded them); `at - quotas.*.at` is their age. |
| `quotas.*.pending` | bool | True when the values are older than 15 minutes and are kept only for their shape; treat them as unknown. |
| `quotas.*.windows` | list | Quota windows: Claude and Codex shortest first; Antigravity Gemini first. |
| `quotas.*.windows[].name` | string | `"5h"`, `"week"`, a span such as `"7d00h"` (Codex), or the reported kind. |
| `quotas.*.windows[].group` | string | `"session"`, `"weekly"`, and so on. |
| `quotas.*.windows[].used_percent` | float | Share of the window used. |
| `quotas.*.windows[].resets_at` | float or null | Reset time. Null for an unused Antigravity window. |
| `quotas.*.windows[].scope` | string or null | Model or model group the window applies to, if scoped. |
| `quotas.*.windows[].active` | bool | True for the window that governs the Claude account. |
| `quotas.*.spend` | object or null | Claude extra-usage credits: `used`, `cap`, in major currency units. |
| `quotas.*.credits` | object or null | Antigravity AI credits: `remaining`, an integer with no cap. |
| `sessions` | list | One row per session and project, sorted by `--sort`, largest first. |
| `sessions[].source` | string | `"cc"`, `"cx"`, or `"ag"`. |
| `sessions[].session_id` | string | The whole session ID. |
| `sessions[].session` | string | Its first 12 characters, for display. Two sessions can share them. |
| `sessions[].parent_session_id` | string or null | The session that started this one as a subagent. Always null for Claude, which counts subagents in their parent's session. |
| `sessions[].project` | string | Last component of the working directory. |
| `sessions[].model` | string | Model of the main thread's latest request. |
| `sessions[].ctx` | int | Main thread's current context, in tokens. |
| `sessions[].cache` | float | Percent of input tokens read from cache. |
| `sessions[].input`, `cache_write`, `cache_read`, `output` | int | Tokens of each billed kind, unweighted. `input` leaves out cached tokens. |
| `sessions[].cache_5m`, `cache_1h` | int | The part of `cache_write` in each cache tier. Zero for Codex, which reports no tier. |
| `sessions[].think` | int | Reasoning tokens. |
| `sessions[].weight` | float | Weighted tokens in the window, subagents included. |
| `sessions[].rate` | float | Weighted tokens per minute over the last five minutes. |
| `sessions[].cost` | float or null | Dollars. Leaves out requests with no known price; null if none has one. |
| `sessions[].cost_source` | string or null | `"reconciled"`: all at rates solved from what Claude Code billed. `"estimated"`: some or all at list price, or some left out. Null if there is no cost to explain. |
| `sessions[].calls` | int | Requests in the window. |
| `sessions[].first`, `sessions[].last` | float | Times of the first and last request in the window. |
| `sessions[].fanout` | bool | The session started subagents. |

A session that ran in several directories has one row per project. Sum
rows by `session_id` to total a session.

Schema 3 changed what schema 2 reported for a session and a cost:

- `session_id` is the whole ID, beside the short `session`. `matched` in `burn
  session` lists whole IDs.
- `cost` and `premium_cost` are null, not zero, when no price is known, and
  `cost_source` says where each figure came from.
- `premium_cost` prices each request for the agent and model that made it. It
  was priced for every agent at an average of Claude Code's rates.
- `parent_session_id` and the token counts are new.

Schema 2 replaced schema 1's `quota`, `quota_at`, `quota_pending`, `spend`,
and `codex` fields with `quotas`.

### Report documents

Every report has `schema` and `at`. All but `verify` also have
`window_minutes`, `source`, `project` (the filters used, or null) and
`totals`. `totals` covers everything selected, so it can exceed the sum of a
list that `--top` cut. Fields named as in `sessions[]` above mean the same.
Every `cost` or `premium_cost` has a `cost_source` beside it, and every
`session` a `session_id`.

| Command | Field | Meaning |
| --- | --- | --- |
| `tools` | `totals` | `tools` (how many), `added`, `carried`, `cost`. |
| | `tools[]` | `name`, `calls`, `added`, `carried`, `cost`; largest `carried` first. |
| `turns` | `totals` | `turns`, `calls`, `weight`, `cost`. |
| | `turns[]` | `when`, `source`, `session`, `project`, `calls`, `weight`, `cost`, and the whole `prompt`; most expensive first. |
| `session` | `matched` | The whole session IDs each given ID matched; an empty list for none. |
| | `totals` | `sessions`, `compactions`, `calls`, `first`, `last`, `weight`, `cost`, `cache`, the six token counts, `think`, `fanout`, `models[]`. |
| | `sessions[]` | The same usage fields for one session, with `session`, `parent_session_id`, `source`, `projects`, `ctx`, `peak` (largest context), `compactions`, and `tools[]` as above; heaviest first. |
| | `models[]` | `model`, `calls`, `weight`, `cost`; heaviest first. |
| `cost` | `rates[]` | `model`, `dollars_per_weighted_mtok`, `samples` (sessions it was solved from). |
| | `totals` | `projects`, `calls`, `weight`, `cost`. |
| | `projects[]` | `source`, `project`, `calls`, `weight`, `cost`; most expensive first. |
| `waste` | `idle_seconds` | A longer gap than this counts as idle. |
| | `totals` | `sessions`, `idle_tokens`, `idle_events`, `churn_tokens`, `premium_tokens` (weighted), `premium_cost`. |
| | `sessions[]` | `session`, `cache_write`, `cache_5m`, `cache_1h`, `resumes`; most `cache_write` first. |
| `verify` | `summary` | `count`, `median` and `worst` of `unseen`; null with no sessions. |
| | `sessions[]` | `session`, `observed`, `billed`, `unseen` (percent of billed; negative when `burn` overcounts), `fanout`; widest gap first. |

`burn verify` covers all of Claude's history. `--window`, `--source` and
`--top` do not narrow it. Its JSON lists every session; the text view hides
gaps under 15%.

An Antigravity session's subagents run as sessions of their own, so its
`fanout` marks usage that its row does not include. Claude's subagents are
counted in the session that started them.

## Package layout

`burn.tui` is fully downstream of the rest of `burn`. It imports the library;
the library must never import it, or `rich`, not even inside a function.

The one exception is the command itself: `burn/cli.py` imports `burn.tui`
inside the function that draws, and never on a `--json` path. Code that both
sides need belongs in the library. `tests/test_isolation.py` checks that
`import burn` and `--json` load neither package.

`burn/agents/` holds everything specific to one agent, in a module of its own.
Its `Harness` says where its transcripts are and how to parse them, and gives
the label and color of its meters. Its `Account` asks for its quota, once;
`QuotaService` decides when to ask and keeps the answers. To add an agent, name
it in `burn.model.Source`, write its module, and list it in
`burn/agents/registry.py`.

## Requirements

- macOS or Linux
- Python 3.13 or later
- `uv`
- A terminal that supports the live view

The runtime Python dependencies are `rich` and `certifi`.
