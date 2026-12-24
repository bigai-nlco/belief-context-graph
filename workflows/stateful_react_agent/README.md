# Stateful ReAct Agent

`stateful-react-agent` runs one ReAct agent in a per-task workspace. It is the
default pipeline for the single-agent benchmark families, including research and
file benchmarks. It supersedes the removed `react_base` workflow while retaining
web research, mounted-input inspection, and persistent deliverables under
`/outputs`.

## Architecture

```mermaid
flowchart LR
    Q[Question and metadata] --> P[Profile loader]
    P --> W[Per-task sandbox workspace]
    W --> L[ReAct loop]
    L --> H[Full transcript and checkpoints]
    H -->|older completed steps| G[BCG construction service]
    G -->|acknowledged prefix| C[Frozen graph and task state]
    H -->|human requests and open tail| C
    C --> L
    L -->|tool call| T[Web, shell, and file tools]
    T --> L
    L -->|no tool / finalization guard| A[Final answer or deliverables]
```

The workflow uses the shared `run_agent_loop` kernel with stateful observers for
wall-clock enforcement, BCG memory, repeated-text detection, stuck-target
handling, and final-answer recovery. A no-tool assistant response is terminal.

## Context modes

Single-agent ReAct offers graph-backed modes and three graph-free baselines,
**Default**, **Simple Default**, and **FrontierAgent (Single Agent)**. Existing profiles still default to BCG.
Select the context mode independently of the Agent model in the Studio launch dialog.

**Simple Default** (`agent.context_mode: simple_default`, or the named profile
`simple_default`) uses [FrontierAgent's single-agent `simple` retention](https://github.com/ApodexAI/FrontierAgent/blob/2251856f88a4fbbfe0dcaa6a3a54e8dc1d2bcdc7/workflows/stateful_react_agent/profiles/simple.yaml).
At each completed tool step AgentCore keeps the latest **five tool results** verbatim,
counting parallel results separately. It replaces older tool bodies with its native
short call/source card only when smaller. Tool call IDs, order, user messages
and assistant messages (including replayable reasoning) are retained. This is
not a five-turn window or a token-limit trigger: no Graph, spill, LLM summary,
or extra answer-retry prompt is used within a task. The model can still hit its
context limit. The benchmark's tools, report instructions and Judge are unchanged.

**FrontierAgent (Single Agent)** (`agent.context_mode: benchmark_default`, or `--profile benchmark_default`) uses the [upstream single-agent benchmark policy](https://github.com/ApodexAI/FrontierAgent/blob/2251856f88a4fbbfe0dcaa6a3a54e8dc1d2bcdc7/workflows/stateful_react_agent/profiles/benchmark.yaml). AgentCore estimates the next input against the selected model's window using actual provider usage when available. At the default 80% threshold it first attempts deterministic tool-result compaction (five most recent results in tier 1). If still above the 60% relief target, it can summarize the older middle with the same Agent model, keeping the original question and a recent tail (15 messages by default, aligned to tool exchanges). No Graph service is used. The Agent token total includes any summary calls; the turn count does not. `--profile benchmark` retains its existing BCG meaning.

**Default** sends the chronological system instructions, user messages, assistant
replies and tool results through the normal provider history handling. It does
not project history to two recent steps, start or contact a Graph service, inject
Graph guidance, expose `bcg_recover`, or flush a final Graph. Existing tool-output
processing, repetition guards, model context-size limits and turn/time limits
still apply. This mode adds no automatic history compaction. Tools, sandboxing,
Agent model settings and report judging otherwise remain the same.

To select it outside Studio, add this key to a copy of your existing ReAct YAML
profile while preserving its other settings:

```yaml
agent:
  context_mode: default  # bcg restores Graph-backed context
```

## BCG memory

The single-agent workflow and [Agent Team](../agent_team/README.md#bcg-multi-agent-memory) use the same monotonic prefix projection.

1. The observer records user messages and original tool results. The graph service ingests completed steps with the following assistant turn as lookahead.
2. The runtime projects the acknowledged steps up to the folded boundary into a belief graph and task state. It keeps later steps as raw messages. The organizer can also update the folded region when safety-valve folds have accumulated.
3. The request window prices messages, tools and continuation content. Under pressure it advances the boundary one acknowledged step at a time. Provider overflow retries use the same prefix.
4. A recovery call fetches the raw evidence around a belief's source coordinates. The saved state retains the frozen mapping for session recovery.

### Setup

Use the [graph server instructions](../../README.md#3-start-the-bcg-graph-server). Configure the endpoint and optional HTTP gateway key in the agent environment.

```dotenv
BCG_GRAPH_URL=http://127.0.0.1:8850
BCG_GRAPH_TIMEOUT=120
BCG_GRAPH_API_KEY=
```

Inside Docker, `127.0.0.1` refers to the container. Set `BCG_GRAPH_URL` to an
address reachable **from that container**, such as a configured host gateway.
Only send private workspace/tool contents to a graph server you trust.

### Records and recovery

Terminal sessions write `bcg/state.json` and `bcg/requests.jsonl` below their
session run directory (`.apodex/runs/<session-id>/` by default). Benchmark tasks
write them under the task's artifact directory, not in a shared global graph.
State includes the graph ID, acknowledged turns, snapshot and captured source
results, with owner-only file permissions. Graph server outputs still live in
the server's configured output directory, under that graph ID.

Request logs record the projected input, fold boundary, budget telemetry and fallback reasons. The full transcript remains available for replay.

## Loop guardrails

Three profile keys arm the reasoning-runaway watchdog; absent or `0` leaves each
one off.

| Key | Shipped value | Effect |
|---|---:|---|
| `reasoning_only_timeout_s` | 120 | Abort a streamed reply that has produced only reasoning for this long |
| `reasoning_only_max_tokens` | 16384 | Abort it at this many estimated reasoning tokens |
| `logical_call_timeout_s` | 900 | Bound one logical LLM call across admission wait, every physical attempt, and retry backoff |

Setting either `reasoning_only_*` key puts the loop on the streaming request
path, which is the only place the watchdog can see reasoning arrive. Protocols
that never stream (`anthropic`, `responses`, `bedrock`) ignore all three; the
post-hoc reduced-cap resample remains the floor there.

Repetition stop-loss is observer-side:

| Observer | Signal | Action |
|---|---|---|
| `DuplicateQueryRollbackObserver` | A `web_search` request already executed in this loop **and returned content** | Pops the turn before the search runs and re-samples, without spending a `max_turns` slot. Never pops a batch carrying a terminal tool |
| `RepetitionGuard` | Consecutive turns with byte-identical tool calls | Hint at 3; stop at `stop_after` where stopping is affordable |
| `TextRepetitionGuard` | Near-verbatim assistant prose across turns | Hint, then stop where stopping is affordable |

`RepetitionGuard` is the only one of the three that can end a loop whose
repetition lives entirely in the tool channel: the rollback's budget expires
into permanent let-through, and `TextRepetitionGuard` needs visible prose,
which a `thinking_format: tag` model does not produce while looping. Its
`stop_after` is therefore enabled wherever a truncated run is recoverable.

The reasoning token cap is load-invariant; `reasoning_only_timeout_s` is wall
clock and its token-equivalent shrinks as endpoint concurrency rises. Trust
the token cap when tuning.

## Profiles

| Profile | Context | Model configuration |
|---|---|---|
| `simple` | BCG prefix + open tail + all user inputs | `OPENAI_*` |
| `benchmark` | Same BCG context, benchmark budgets/tools | `OPENAI_*` |
| `tui` | Same BCG context, resumable full transcript | `OPENAI_*`, aligned web tools, task board |

BCG configuration is under `agent.bcg`; the shipped values read the
`BCG_*` environment variables above. The retired aliases `keep5` → `benchmark`,
`Apodex1.1-solve` → `tui`, and `default` → `simple` select BCG unless
`agent.context_mode` explicitly selects Default. The `default` profile alias is
not the Default context mode. Old
`keep_last_k` and `context_compaction` keys no longer control ReAct. The aliases
do **not** reproduce the previous baseline's context behavior.

## Run

```bash
uv sync --extra eval --extra sandbox --extra document-readers --extra graph
cp .env.example .env

uv run python -m benchmarks.public.runner.run_subprocess \
  --benchmark browsecomp --pipeline stateful-react-agent \
  --profile simple --limit 1 --concurrency 1 \
  --out ./results/stateful-smoke
```

For file tasks:

```bash
uv run python -m benchmarks.public.runner.run_subprocess \
  --benchmark officeqa --pipeline stateful-react-agent \
  --profile benchmark --fs-mode --limit 1 --concurrency 1 \
  --out ./results/officeqa-smoke
```

The runner mounts benchmark inputs read-only at `/inputs`, gives the agent a
per-question `/workspace`, and preserves `/outputs` for grading when the benchmark
requests deliverables.

## Sandbox modes

`SANDBOX_BACKEND=auto` selects bubblewrap when available and otherwise fails with
setup guidance. `bwrap` requires Linux user namespaces. `container` is only safe
when FrontierAgent already runs inside an isolated task container; it must not be
used as an unisolated host fallback. See [framework sandboxing](../../docs/framework.md#sandboxing).

Set `REACT_NO_WEB=1` to remove web tools and `BASH_ALLOWLIST_MODE` to override the
profile's shell command policy. Authorization and sandbox failures are fail-closed.
