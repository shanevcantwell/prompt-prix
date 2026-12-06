# Architecture

prompt-prix is an MCP toolkit for multi-model testing and agentic self-improvement. 9 stateless tools dispatched over MCP stdio for completion, judging, semantic drift, ReAct execution, prompt geometry, and trajectory analysis. Both a Gradio UI (for humans) and the MCP protocol server (for agents) consume the same stateless tool layer.

## Four-Layer Architecture

Per [ADR-006](adr/ADR-006-adapter-resource-ownership.md), every import in the codebase follows this strict layer model:

```
┌─────────────────────────────────────────────────────────────────┐
│                        ORCHESTRATION                            │
│  BatteryRunner │ ConsistencyRunner │ ComparisonSession          │
│                                                                 │
│  • Zero mode awareness — doesn't know react from single-shot   │
│  • Calls execute_test_case(), receives CaseResult              │
│  • Controls concurrency, validation pipeline (refusal → drift) │
│  • NEVER IMPORTS: adapters/*, ServerPool, ConcurrentDispatcher  │
└───────────────────────────┬─────────────────────────────────────┘
                            │ execute_test_case(test, model_id, ...)
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                     DISPATCH (react/dispatch.py)                │
│                                                                 │
│  execute_test_case() — the ONLY place that reads test.mode      │
│    mode=None    → _execute_single_shot() → complete_stream()    │
│    mode="react" → _execute_react() → react_step() × N          │
│                                                                 │
│  Returns CaseResult(response, latency_ms, react_trace)          │
│  Raises ReactLoopIncomplete on cycle / max_iterations           │
└───────────────────────────┬─────────────────────────────────────┘
                            │ MCP tool call
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                       MCP PRIMITIVES                            │
│  complete │ react_step │ judge │ drift │ list_models            │
│  geometry (analyze/generate variants)                           │
│  trajectory (analyze/compare trajectories)                      │
│                                                                 │
│  • Receives adapter via registry (get_adapter())                │
│  • Stateless — no mode awareness                                │
│  • Exposed over JSON-RPC via server.py (prompt-prix-mcp)        │
└───────────────────────────┬─────────────────────────────────────┘
                            │ adapter.stream_completion()
                            ↓
┌─────────────────────────────────────────────────────────────────┐
│                       ADAPTER LAYER                             │
│                                                                 │
│  PooledLocalInferenceAdapter (registry name: lmstudio)          │
│    USES: local-inference-pool (ServerPool, ConcurrentDispatcher)│
│    TRANSPORT: httpx                                             │
│                                                                 │
│  TogetherAdapter                                                │
│    TRANSPORT: httpx (Together AI cloud API)                     │
│                                                                 │
│  HuggingFaceAdapter                                             │
│    TRANSPORT: huggingface_hub                                   │
│                                                                 │
│  CompositeAdapter                                               │
│    Routes model_id → correct child adapter                      │
└─────────────────────────────────────────────────────────────────┘
```

## Layer Import Rules

| Layer | MAY Import | MUST NOT Import |
|-------|------------|-----------------|
| **Orchestration** (BatteryRunner, ConsistencyRunner, ComparisonSession) | `react.dispatch`, `mcp.tools.*`, `mcp.registry` | `adapters/*`, ServerPool, ConcurrentDispatcher |
| **Dispatch** (`react/dispatch.py`) | `mcp.tools.*`, `react.schemas`, `react.cycle_detection` | `adapters/*`, orchestration |
| **MCP Primitives** | `adapters.base.HostAdapter` (protocol), `mcp.registry` | Concrete adapter classes, ServerPool |
| **Adapters** | httpx, internal utilities | Nothing from orchestration or MCP |

> **Resource ownership:** The [pooled local adapter](../prompt_prix/adapters/pooled_local.py) is the production boundary for `ServerPool` and `ConcurrentDispatcher`. Gradio and the CLI orchestrate batteries through shared runners; neither the runners nor their consumers inspect pool internals to report progress.

## Entry Points

All entry points bootstrap with `register_default_adapter()` and consume `mcp/tools/*`:

| Command | Module | Audience | Transport |
|---------|--------|----------|-----------|
| `prompt-prix` | `main.py` | Humans | Gradio web UI |
| `prompt-prix-cli` | `cli.py` | Agents / scripts | CLI (structured JSON output) |
| `prompt-prix-mcp` | `mcp/server.py` | Agents | MCP stdio (JSON-RPC) |

The **CLI** is the primary agent interface for battery-level operations. One invocation runs the test matrix and writes JSON to stdout or a file. Progress streams to stderr. See [Battery CLI](README.md#battery-cli) for the two report shapes.

`server.py` registers 9 tools with FastMCP via `add_tool()` for iteration-level primitives (e.g., `react_step()`). Agents that need per-step control launch `prompt-prix-mcp` as a subprocess.

## Agentic Consumption

In the [LAS](https://github.com/shanevcantwell/langgraph-agentic-scaffold) stdio integration, Prix provides per-step primitives rather than owning a specialist loop:

- **ReAct execution**: In tool-forwarding mode LAS passes `mock_tools=None` to `react_step`. Prix returns `pending_tool_calls` for ordinary tool calls; LAS owns real service dispatch, builds trace entries with observations, and supplies them on the next step.
- **Response evaluation**: `judge()` and `calculate_drift()` evaluate whether specialist responses meet criteria.
- **Model audition**: `complete()` + `judge()` across multiple models to select the best specialist for a task.
- **Adapter auto-registration**: The MCP server reads environment variables at startup and registers all configured adapters (LM Studio, Together AI, HuggingFace). When multiple are configured, a CompositeAdapter routes by model_id.

See [MCP_TOOLS.md](MCP_TOOLS.md) for function result shapes, the tested SDK import limitation and timeout guidance.

## Directory Structure

```
prompt_prix/
├── main.py              # Gradio UI entry point (prompt-prix command)
├── cli.py               # CLI entry point (prompt-prix-cli command)
├── __main__.py          # python -m prompt_prix support
├── ui.py                # Gradio UI definition
├── ui_helpers.py        # Shared UI utilities
├── handlers.py          # Shared event handlers (fetch, stop)
├── state.py             # Global mutable state
├── core.py              # ComparisonSession (orchestration)
├── config.py            # Pydantic models, constants, env loading
├── parsers.py           # Input parsing utilities
├── tool_parsers.py      # Tool call parsing (LiquidAI, Hermes, OpenAI formats)
├── export.py            # Report generation
├── battery.py           # BatteryRunner (orchestration) — calls execute_test_case()
├── consistency.py       # ConsistencyRunner — multi-run variance testing
├── semantic_validator.py # Response validation (refusals, tool calls, verdicts)
├── react/               # ReAct loop execution
│   ├── dispatch.py      # execute_test_case() — single dispatch (ONLY mode reader)
│   ├── schemas.py       # ReActIteration, ToolCall data models
│   └── cycle_detection.py # Stagnation / cycle detection
├── mcp/
│   ├── server.py        # MCP protocol server (FastMCP over stdio) — agent entry point
│   ├── registry.py      # Adapter registry + register_default_adapter()
│   └── tools/
│       ├── complete.py  # complete (MCP tool), complete_stream (internal)
│       ├── react_step.py # Stateless single ReAct iteration primitive
│       ├── drift.py     # Embedding-based semantic drift calculation
│       ├── geometry.py  # Prompt variant generation and distance analysis
│       ├── trajectory.py # Semantic velocity/acceleration analysis
│       ├── judge.py     # LLM-as-judge evaluation
│       ├── list_models.py
│       └── _semantic_chunker.py  # Shared helpers for semantic-chunker tools
├── tabs/
│   ├── battery/
│   │   ├── handlers.py  # Battery-specific handlers
│   │   └── ui.py        # Battery tab UI components
│   └── compare/
│       ├── handlers.py  # Compare-specific handlers
│       └── ui.py        # Compare tab UI components
├── adapters/
│   ├── base.py          # HostAdapter protocol
│   ├── schema.py        # InferenceTask and shared adapter types
│   ├── pooled_local.py  # Local admission, routing and streaming transport
│   ├── lmstudio.py      # LMStudioAdapter compatibility wrapper
│   ├── together.py      # TogetherAdapter (Together AI cloud API)
│   ├── huggingface.py   # HuggingFaceAdapter (HuggingFace Inference API)
│   └── composite.py     # CompositeAdapter (routes model_id → child adapter)
└── benchmarks/
    ├── base.py          # BenchmarkCase dataclass
    ├── custom.py        # CustomJSONLoader (JSON/JSONL)
    └── promptfoo.py     # PromptfooLoader (YAML format)
```

## Adapter Layer

All adapters implement the `HostAdapter` protocol:

```python
class HostAdapter(Protocol):
    async def get_available_models(self) -> list[str]: ...
    def get_models_by_server(self) -> dict[str, list[str]]: ...
    def get_unreachable_servers(self) -> list[str]: ...
    async def stream_completion(self, task: InferenceTask) -> AsyncGenerator[str, None]: ...
```

| Adapter | Backend | Transport | Resource Model |
|---------|---------|-----------|----------------|
| `PooledLocalInferenceAdapter` | Configured OpenAI-compatible local servers | httpx | Per-server slots and a model-drain guard via [local-inference-pool](https://github.com/shanevcantwell/local-inference-pool); `LMStudioAdapter` is a compatibility wrapper |
| `TogetherAdapter` | Together AI cloud | httpx | API key, model list |
| `HuggingFaceAdapter` | HuggingFace Inference API | huggingface_hub | HF token, model list |
| `CompositeAdapter` | Routes to child adapters | — | Wraps multiple adapters, routes by model_id |

Each adapter encapsulates its internals — orchestration never sees backend-specific classes. The `CompositeAdapter` is created automatically by the registry when multiple adapters are configured.

### local-inference-pool

The dependency version comes from [pyproject.toml](../pyproject.toml). The pool tracks advertised models and active request slots; it does not route a different model to a server while the current model has an active request there. The dispatcher assigns eligible slots and handles cancelled waiters. The adapter releases its acquired slot in `finally`. Slot counts describe client-side admission, not GPU utilization.

## Timeout Contract

### Current behavior: submission is not admission

For a single-run battery without a judge, [BatteryRunner](../prompt_prix/battery.py) warms one model, schedules all its tests, and marks each one `RUNNING` before calling dispatch. The pooled adapter still needs a slot. In pinned pool v0.6.0, [`submit(model_id)`](https://github.com/shanevcantwell/local-inference-pool/blob/v0.6.0/local_inference_pool/dispatcher.py#L54-L103) starts a **60-second wait per submission** by default. These timers start nearly together. This is neither an unbounded wait nor a deadline on the whole battery. The 300-second wait described in [ADR-008](adr/ADR-008-judge-scheduling.md) is a historical observation, not the current pool default.

| Clock | Owner | Scope |
|---|---|---|
| Caller deadline, if set | MCP client or invoking process | End-to-end wall time; independent of the clocks below. |
| Slot acquisition | Local adapter / dispatcher | Wait for eligible capacity **before** the HTTP request. Expiry is an infrastructure error, not a model answer. |
| Inference I/O | Adapter transport | After acquisition, `task.timeout_seconds` configures HTTPX I/O timeouts. It is not a total generation or batch wall-clock limit. |

[Gradio's Battery handler](../prompt_prix/tabs/battery/handlers.py) passes **Timeout** to the runner and **Parallel Slots** to adapter registration. The [CLI](../prompt_prix/cli.py) also passes `--timeout` to inference. Neither timeout control changes the slot wait. Increasing slots changes concurrency, not the timeout contract.

### Implications for MCP clients

**Single primitive call** (`complete`, `judge`, `react_step`): Wall time includes admission wait and inference. A client deadline can expire in either stage; a longer client budget does not extend the dispatcher's acquisition timeout.

**`react_step` in a loop**: Each step makes a new inference request with its own clocks. The caller controls the loop, including time spent executing any forwarded tool calls.

### What happens on MCP connection drop

A client timeout is not proof that cancellation reached the server or remote generation stopped. If cancellation reaches `submit()` before it returns a URL, the dispatcher handles cleanup, including a concurrent slot grant. After return, the adapter owes one discharge. On a connection or I/O timeout the current adapter calls `report_server_error()` and then `release_server()` in `finally`; the pinned pool already discharges a slot on the first call. With two active requests this can undercount the remaining one ([Prix #180](https://github.com/shanevcantwell/prompt-prix/issues/180), [LIP #2](https://github.com/shanevcantwell/local-inference-pool/issues/2)). A closed UI is not evidence of correct slot accounting.

### Setting client-side timeout

For LAS or other MCP clients, recommended `timeout_ms`:

| Tool | Recommended | Rationale |
|------|-------------|-----------|
| `list_models` | 30s | Network round-trip to each server |
| `complete` | 600s | Outer client budget, not an admission guarantee |
| `react_step` | 600s | Same as `complete` (one inference call) |
| `judge` | 600s | Same as `complete` (uses LLM inference internally) |
| `calculate_drift` | 10s | Near-instant embedding cosine distance |
| `analyze_variants`, `analyze_trajectory`, `compare_trajectories` | 10s | Embedding-based, no LLM inference |
| `generate_variants` | 600s | Uses LLM inference |

## Battery Execution: Pipelined Judging

When a judge model is selected, BatteryRunner uses **pipelined execution** — judge tasks are submitted eagerly as inference results complete, rather than waiting for all inference to finish first:

```
Without pipelining (original two-phase, ADR-008):
  Phase 1: [inference][inference][inference][inference]
  Phase 2:                                              [judge][judge][judge][judge]

With pipelining:
  GPU0:    [inference][inference][judge][judge][judge]    ← GPU0 idles early, starts judging
  GPU1:    [inference][inference][inference][inference]   ← GPU1 still doing heavy models
```

The `current_model` drain guard on `ServerPool` is the enabler — judge tasks queue in the dispatcher until a server drains its inference model. When no judge model is set, `_execute_inference_phase()` runs directly with no pipelining overhead.

See [ADR-008](adr/ADR-008-judge-scheduling.md) for the evolution from two-phase to pipelined scheduling.

## ReAct Loop Execution

Tests with `mode="react"` evaluate multi-step tool-use loops. The key design decision: **a react loop is just another way to produce a pass/fail verdict for a (test, model) cell.** React tests flow through the same orchestration pipeline as standard tests — they get drift validation, judge evaluation, and consistency testing for free.

`execute_test_case()` in `react/dispatch.py` is the **only place** that reads `test.mode`. Orchestration above and MCP tools below have zero mode awareness.

The react loop:
1. Calls `react_step()` MCP primitive (stateless — takes trace in, returns one step out)
2. Accumulates `ReActIteration` objects in the trace
3. Checks for stagnation via `detect_cycle_with_pattern()` after each step
4. Completes on text only (no tool calls) or an intercepted `DONE` call
5. Raises `ReactLoopIncomplete` on cycle detection or `max_iterations` exhaustion

`react_step()` supports two dispatch modes:
- **Mock dispatch** (`mock_tools={...}`): tool calls are resolved against mock responses and returned as `new_iterations`. Used by prompt-prix's internal `_execute_react()` for deterministic evaluation.
- **Tool-forwarding** (`mock_tools=None`): tool calls are parsed but not dispatched — returned as `pending_tool_calls` for the caller to execute against real services and feed back via `trace`. Used by LAS for driving ReAct loops against real containerized services.

| Outcome | Result |
|---------|--------|
| Loop completes (final text answer) | `RunResult(COMPLETED)` |
| Cycle detected or max iterations | `RunResult(SEMANTIC_FAILURE)` |
| Infrastructure error | `RunResult(ERROR)` |

## Consistency Testing

`ConsistencyRunner` repeats each (test, model) cell N times to identify inconsistent results. It generates seeds for the repeats; only single-shot dispatch passes them to inference.

| Status | Symbol | Meaning |
|--------|--------|---------|
| `CONSISTENT_PASS` | ✓ | N/N runs passed |
| `CONSISTENT_FAIL` | ❌ | 0/N runs passed |
| `INCONSISTENT` | 🟣 3/5 | Some runs passed, some failed |

See [ADR-010](adr/ADR-010-consistency-runner.md) for rationale.

## Semantic Validation

Battery tests validate responses beyond HTTP success (`semantic_validator.py`):

| Check | Trigger | Failure Reason |
|-------|---------|----------------|
| **Empty response** | Response is empty/whitespace | "Empty response" |
| **Refusal detection** | Matches refusal phrases | "Model refused: '{phrase}'" |
| **Tool call required** | `tool_choice: "required"` | "Expected tool call but got text response" |
| **Tool call forbidden** | `tool_choice: "none"` | "Tool call made when tool_choice='none'" |
| **Verdict matching** | `pass_criteria` contains verdict | "Verdict mismatch: expected X, got Y" |

Checks run in order (first failure wins). Verdict matching enables judge competence tests — testing whether a model can correctly judge other outputs.

| Status | Symbol | Meaning |
|--------|--------|---------|
| `COMPLETED` | ✓ | Response passed semantic validation |
| `SEMANTIC_FAILURE` | ❌ | Response received but failed semantic check |
| `ERROR` | ⚠ | Infrastructure error (timeout, connection, etc.) |

## Battery File Formats

**Required fields:** `id`, `user`

**Optional fields:** `name`, `category`, `severity`, `system`, `messages`, `tools`, `tool_choice`, `response_format`, `mode`, `mock_tools`, `max_iterations`, `expected`, `pass_criteria`, `fail_criteria`, `expected_response`

**Formats:** JSON (with `prompts` array), JSONL (one per line), Promptfoo YAML (with `prompts` + `tests`).

Promptfoo vars extraction:

| Var | BenchmarkCase field | Purpose |
|-----|-------------------|---------|
| `expected_verdict` | `pass_criteria` | Rubric text for LLM judge evaluation |
| `expected_response` | `expected_response` | Exemplar text for embedding drift comparison |
| `category` | `category` | Test category for filtering/grouping |
| `system` | `system` | System message |
| `user` | `user` | User message |

Promptfoo `assert` blocks are logged but **not evaluated** (warning emitted).

## Integration Points

All inference servers must expose OpenAI-compatible endpoints (`GET /v1/models`, `POST /v1/chat/completions`). Supported: LM Studio, Ollama, vLLM, llama.cpp server, any OpenAI-compatible proxy. See [ADR-003](adr/003-openai-compatible-api.md).

## Architecture Decision Records

| ADR | Decision |
|-----|----------|
| [001](adr/001-use-existing-benchmarks.md) | Use existing benchmarks (BFCL, Inspect AI) instead of custom eval schema |
| [002](adr/002-fan-out-pattern-as-core.md) | Fan-out pattern as core architectural abstraction |
| [003](adr/003-openai-compatible-api.md) | OpenAI-compatible API as sole integration layer |
| [006](adr/ADR-006-adapter-resource-ownership.md) | Adapters own their resource management (ServerPool internal to LMStudioAdapter) |
| [007](adr/ADR-007-cli-interface-layer.md) | CLI interface layer above orchestration |
| [008](adr/ADR-008-judge-scheduling.md) | Pipelined judge scheduling for multi-GPU efficiency |
| [009](adr/ADR-009-interactive-battery-grid.md) | Dismissible dialog for battery grid cell detail |
| [010](adr/ADR-010-consistency-runner.md) | Multi-run consistency analysis (proposed) |
| [011](adr/ADR-011-embedding-based-validation.md) | Embedding-based semantic validation (proposed) |
| [012](adr/ADR-012-compare-to-battery-export.md) | Compare to Battery export pipeline (proposed) |
| [013](adr/ADR-013-semantic-chunker-mcp-primitives.md) | Semantic-chunker MCP primitives (geometry, trajectory) |
| [014](adr/ADR-014-mcp-ext-apps-battery-dashboard.md) | MCP protocol server — FastMCP over stdio for agent access |
