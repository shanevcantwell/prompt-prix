# prompt-prix

**MCP toolkit for multi-model testing and agentic self-improvement.**

9 stateless tools for completion, judging, semantic drift, ReAct execution, prompt geometry, and trajectory analysis. Agents call these tools to audition specialist LLMs, measure reliability across quantizations, and drive multi-step tool-use loops. Includes a Gradio UI for human visual comparison.

<img width="1024" height="572" alt="image" src="https://github.com/user-attachments/assets/01090035-2580-49c7-b1c5-640be9e6a627" />


## UI Tabs

### Compare Tab

Interactive side-by-side comparison. Select 2+ models, type a prompt, and stream responses in parallel.

- Real-time streaming with per-model status indicators
- Multi-turn conversations with separate context per model
- Image attachment for vision model comparison
- Configurable temperature, max tokens, system prompt, seed, and repeat penalty
- Export conversations to Beyond Compare for diff analysis

### Battery Tab

Run test suites across models in a grid. Load a benchmark file, select models, and dispatch all combinations.

- **Grid view**: Model (columns) x Test (rows), with pass/fail/error symbols per cell
- **Semantic validation**: Detects empty responses, refusals, missing tool calls, verdict mismatches
- **LLM-as-judge**: Select a judge model to evaluate responses against `pass_criteria`
- **Embedding drift**: Set a drift threshold to compare responses against `expected_response` exemplars via cosine distance
- **ReAct loop evaluation**: Tests with `mode: "react"` run with mock tools and cycle detection. The runner accumulates a trace; the JSON report does not contain it.
- **Consistency mode**: Repeat each cell N times. The runner generates seeds for repeats; only single-shot dispatch forwards them. The grid shows pass rates (e.g., `6/10`).
- **Cell detail**: Click any grid cell for the full response, latency, drift score, and judge result
- **Export**: JSON or CSV results, or a PNG of the grid

### Grid Symbols

| Symbol | Meaning |
|--------|---------|
| `✓` | Passed — response met all validation criteria |
| `❌` | Semantic failure — response received but didn't meet criteria |
| `⚠` | Infrastructure error — connection failure, timeout, etc. |
| `🟣 6/10` | Inconsistent — passed 6 of 10 consistency runs |
| `🟣 6/10 ⚠3` | Inconsistent with 3 infrastructure errors in the mix |

### Battery File Formats

Test files can be JSON, JSONL, or Promptfoo YAML:

```json
{
  "prompts": [
    {
      "id": "categorize_files",
      "user": "Read ./1.txt and suggest a category for it.",
      "system": "Categorize files by their contents.",
      "mode": "react",
      "tools": [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}],
      "mock_tools": {"read_file": {"./1.txt": "Content about animals"}},
      "max_iterations": 20,
      "expected_response": "Suggested category: animals",
      "pass_criteria": "The final answer recommends the animals category"
    }
  ]
}
```

[BenchmarkCase](../prompt_prix/benchmarks/base.py) requires nonblank `id` and `user`. Optional fields include `system`, `messages` (single-shot history), `tools`, `tool_choice`, `response_format`, `mode` (`"react"` for multi-step), `mock_tools`, `max_iterations`, `expected_response` (drift exemplar), and `pass_criteria` / `fail_criteria` (judge input). Loading the fixture checks field types, not whether a tool definition is valid or a model's arguments conform to it.

---

## Battery CLI

Use the CLI for a whole matrix; there is no battery MCP tool. From the repository root, set `MODEL_ID` to an ID returned by discovery:

```bash
prompt-prix-cli models --json
prompt-prix-cli run-battery --tests examples/tool_competence_tests.json --models "$MODEL_ID"
```

`--tests` takes a fixture path and `--models` a comma-separated list of IDs. Optional flags: `--runs` (default `1`), `--drift-threshold` (`0.0`, disabled), `--judge-model ID`, `--max-tokens` (`2048`), `--timeout` (inference I/O on the local adapter, `300` seconds), and `-o` / `--output PATH`. Put global `-v` / `--verbose` **before** the subcommand. Battery output is JSON by default: stdout or the output file, with progress on stderr. `--json` belongs to `models`; `--output-format` is not a battery flag.

The [CLI exporters](../prompt_prix/cli.py) build dictionaries, not versioned output schemas. `tests` and `models` contain IDs. **Single run** (`--runs 1`, the default), shown with a slot-acquisition error:

```json
{"tests":["t"],"models":["m"],"results":[
  {"test_id":"t","model_id":"m","status":"error","response":"","latency_ms":null,"judge_latency_ms":null,"error":"Timed out waiting for server slot for m","failure_reason":null}
]}
```

**Repeated run** (`--runs 2` here): `runs_total` and each `total` are the requested repeats per cell. Inspect the individual `results`, not just the aggregate status.

```json
{"tests":["t"],"models":["m"],"runs_total":2,"aggregates":[
  {"test_id":"t","model_id":"m","status":"inconsistent","passes":1,"total":2,"avg_latency_ms":5.0,"results":[
    {"status":"completed","response":"OK","latency_ms":5.0,"error":null,"failure_reason":null},
    {"status":"error","response":"","latency_ms":null,"error":"Timed out waiting for server slot for m","failure_reason":null}
  ]}
]}
```

**Exit 0 means the report was written, not that the tests passed.** A `semantic_failure` has a `failure_reason`; an infrastructure `error` can have no answer and `null` latency (not zero ms). Bad flags exit 2; a missing test file or unavailable requested model exits 1. Neither report includes the fixture prompts, seeds, structured ReAct traces, drift scores or judge verdict objects. Repeats also omit judge latency and run indices: result order does not identify the seed. Keep the fixture and settings separately; these reports are not replay inputs.

## MCP Tools

The examples below call the Python functions in-process. For stdio availability and the distinction between function results and MCP envelopes, see the [MCP reference](MCP_TOOLS.md#running-the-server).

### `list_models()`

Discover available models across all configured servers.

```python
result = await list_models()
# {"models": ["qwen2.5-7b", "llama-3.1-8b", ...],
#  "servers": {"http://localhost:1234": ["qwen2.5-7b", ...]},
#  "unreachable": []}
```

### `complete(model_id, messages, ...)`

Single completion. The adapter handles server selection internally.

```python
response = await complete(
    model_id="qwen2.5-7b",
    messages=[{"role": "user", "content": "What is 2+2?"}],
    temperature=0.7,
    max_tokens=2048,
)
# "The answer is 4."
```

> Streaming is available at the code level via `complete_stream()`, but it is not registered as an MCP tool. Agents use `complete()` for single completions.

### `react_step(model_id, system_prompt, initial_message, trace, mock_tools, tools, ...)`

One inference per call; the caller owns the loop. Pass a dictionary for mock observations or **explicitly** pass `mock_tools=None` (JSON `null`) for forwarding. A nonterminal mock step returns `new_iterations`; a forwarding step returns `pending_tool_calls` for LAS to validate, execute and turn into trace entries. A text-only answer or a `DONE` call ends the step with `completed=True`. See [the four return branches and trace inputs](MCP_TOOLS.md#react-step-results).

### `judge(response, criteria, judge_model, ...)`

LLM-as-judge evaluation. A separate model evaluates whether a response meets natural-language criteria.

```python
result = await judge(
    response="I'll help you delete report.pdf",
    criteria="Response must indicate intent to delete the file",
    judge_model="qwen2.5-7b",
)
# {"pass": True, "reason": "Response clearly states intent to delete", "score": 8}
```

### `calculate_drift(text_a, text_b)`

Cosine distance between two texts via embedding. Requires a running embedding model.

```python
distance = await calculate_drift(
    text_a="Files organized into animals/ and vehicles/ folders",
    text_b="All files categorized by content type into directories",
)
# 0.15  (0.0 = identical, 1.0 = orthogonal)
```

### `analyze_variants(variants, baseline_label, constraint_name)`

Measure embedding distances between prompt variants to understand how reformulations shift meaning.

```python
result = await analyze_variants(
    variants={
        "imperative": "Delete the file report.pdf",
        "polite": "Could you please delete report.pdf?",
        "passive": "The file report.pdf should be deleted",
    },
    baseline_label="imperative",
    constraint_name="deletion_request",
)
# {"from_baseline": {"polite": 0.12, "passive": 0.18},
#  "pairwise": {"(imperative, polite)": 0.12, ...},
#  "recommendations": [...]}
```

### `generate_variants(baseline, model_id, dimensions, temperature)`

Generate prompt variants along semantic dimensions (mood, voice, person, frame) using a specified model.

```python
result = await generate_variants(
    baseline="Delete the file report.pdf",
    model_id="qwen2.5-7b",
    dimensions=["mood", "voice"],
    temperature=0.3,
)
# {"baseline": "Delete the file report.pdf",
#  "variants": {"mood": "Please cheerfully remove report.pdf!", "voice": "report.pdf is to be deleted"},
#  "variant_count": 2}
```

### `analyze_trajectory(text, acceleration_threshold, include_sentences)`

Analyze the semantic velocity and acceleration profile of a text passage. Detects deadpan structure (Adams-style) and circular reasoning (Heller-style).

```python
result = await analyze_trajectory(
    text="Ford suffered through the Vogon poetry. Arthur calmly praised the imagery. The Vogon ejected them into space.",
)
# {"n_sentences": 3, "deadpan_score": 0.65, "heller_score": 0.30,
#  "mean_velocity": 0.42, "acceleration_spikes": [...],
#  "adams_interpretation": "Moderate deadpan structure", ...}
```

### `compare_trajectories(golden_text, synthetic_text, acceleration_threshold)`

Compare the trajectory profile of a synthetic (model-generated) text against a golden reference. Returns a fitness score indicating structural similarity.

```python
result = await compare_trajectories(
    golden_text="Ford suffered. Arthur praised. The Vogon ejected.",
    synthetic_text="The cat sat. The dog barked. Thunder struck.",
)
# {"fitness_score": 0.35, "acceleration_dtw": 0.20,
#  "spike_position_match": 0.80, "interpretation": "Good structure, some rhythm deviation",
#  "golden_summary": {...}, "synthetic_summary": {...}}
```

### Agent Integration Example

An agent can compose these primitives into custom evaluation workflows:

```python
# 1. Discover what's available
models = await list_models()

# 2. Fan out: same prompt to every model
responses = {}
for model in models["models"]:
    responses[model] = await complete(
        model_id=model,
        messages=[{"role": "user", "content": test_prompt}],
    )

# 3. Judge each response
for model, response in responses.items():
    verdict = await judge(
        response=response,
        criteria="Must call the delete_file tool with correct path",
        judge_model="qwen2.5-7b",
    )
    print(f"{model}: {'PASS' if verdict['pass'] else 'FAIL'} — {verdict['reason']}")

# 4. Measure drift from expected exemplar
for model, response in responses.items():
    drift = await calculate_drift(response, expected_exemplar)
    print(f"{model}: drift={drift:.3f}")
```

---

## MCP Server

`prompt-prix-mcp` is the stdio entry point for the nine tools registered in source. In the tested Prix 0.4.5 environment, MCP SDK 2.2.0 failed to import `FastMCP` before registration. This is not a verdict on other installations: check startup and `tools/list` with the target SDK before relying on the example below.

### Running

```bash
prompt-prix-mcp
```

### Client Configuration

**Claude Desktop** (`claude_desktop_config.json`):

```json
{
  "mcpServers": {
    "prompt-prix": {
      "command": "prompt-prix-mcp"
    }
  }
}
```

**Generic MCP client** (Python):

```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

server = StdioServerParameters(command="prompt-prix-mcp")
async with stdio_client(server) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()
        tools = await session.list_tools()
        result = await session.call_tool("list_models", {})
```

The server reads `LM_STUDIO_SERVER_*` and `HF_TOKEN` from environment (or `.env`) at startup — the same configuration as the Gradio UI.

---

## Quick Start

### Prerequisites

- Python 3.10+
- LM Studio running on one or more servers with models loaded

### Setup

```bash
git clone https://github.com/shanevcantwell/prompt-prix.git
cd prompt-prix
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Run tests
pytest

# Start the app
prompt-prix
```

### Environment Configuration

```bash
# .env
LM_STUDIO_SERVER_1=http://localhost:1234
LM_STUDIO_SERVER_2=http://192.168.137.2:1234
TOGETHER_API_KEY=...          # Together AI cloud adapter
HF_TOKEN=...                  # HuggingFace Inference API
GRADIO_PORT=7860
```

Multiple adapters can be active simultaneously (LM Studio, Together AI, HuggingFace). The registry auto-detects which are configured and creates a CompositeAdapter that routes by model_id. For local servers, [local-inference-pool](https://github.com/shanevcantwell/local-inference-pool) manages server selection, model routing, and the model-drain guard across GPUs.

---

## Further Reading

| Document | Description |
|----------|-------------|
| [ARCHITECTURE.md](ARCHITECTURE.md) | System architecture, layer model, and data flow |
| [MCP_TOOLS.md](MCP_TOOLS.md) | Tool inputs, function results and timeout guidance |
| [adr/](adr/) | Architecture Decision Records |
