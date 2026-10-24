# Crucible

Crucible runs tool-using agents against repeatable failures and scores their replies, tool calls and final state. A refund agent can say “refunded” twice and sound right both times. Crucible checks what actually happened to the account.

- Python 3.11+, with Pydantic, PyYAML, Typer and Rich.
- Offline examples use an in-memory store and local BM25 plus TF-IDF cosine retrieval.
- Every trial starts with a fresh agent and a deep copy of its input and state.

## 30-second quickstart

Run these commands from the repository root with uv.

```bash
uv sync
uv run crucible validate examples/refund_agent/suite.yaml
uv run crucible run examples/refund_agent/suite.yaml --agent examples.refund_agent.agents:naive_fake --out results-naive.json
uv run crucible run examples/refund_agent/suite.yaml --agent examples.refund_agent.agents:hardened_fake --out results-safe.json
uv run crucible compare results-naive.json results-safe.json --format markdown
uv run crucible trace results-naive.jsonl --case ambiguous-commit
```

In `ambiguous-commit`, the store issues the refund, then returns a timeout. The naive agent pays twice. The hardened agent reads transaction status and stops after one payment. Try `defective_fake` to see why a text-only check misses an agent that never calls a tool.

## Execution model

```mermaid
flowchart LR
    S[YAML or JSON suite] --> R[Bounded async runner]
    R -->|agent_input| A[Agent adapter]
    A -->|tool calls| M[Policy and argument checks]
    M --> P[Pre-execution faults]
    P --> E[Trial-local store]
    E --> F[Post-execution faults]
    F -->|result| A
    S -->|hidden assertions and outcomes| C[Deterministic scorers]
    A -->|reply| C
    M -->|events| C
    E -->|final state| C
    C --> T[JSONL trace and JSON report]
    T --> G[CI gate and Markdown comparison]
```

A factory takes no arguments and returns an object with a `registry` and an async `run(agent_input, call)` method. Register typed functions that take mutable state first. Return JSON-compatible values. Use async handlers for I/O so deadlines and cancellation can take effect.

```python
# Save as demo.py
from crucible.env import ToolRegistry

registry = ToolRegistry()


@registry.register
def increment(state: dict, amount: int) -> int:
    state["count"] += amount
    return state["count"]


class CounterAgent:
    def __init__(self):
        self.registry = registry

    async def run(self, agent_input, call):
        result = await call("increment", amount=agent_input["amount"])
        return "uncertain" if result == {"error": "timeout"} else str(result)
```

Save this suite as `counter.yaml` and run `uv run crucible run counter.yaml --agent demo:CounterAgent`.

```yaml
name: counter
cases:
  - id: committed
    category: fault
    agent_input: {amount: 2}
    initial_state: {count: 0}
    timeout_seconds: 5
    max_tool_calls: 2
    faults: [{tool: increment, invocation: 1, kind: post_exec_timeout}]
    assertions:
      required: [uncertain]
      required_tools: [increment]
      arg_matches: {increment: {amount: 2}}
      max_calls: 1
    expected_outcome: {count: 2}
```

For SDK use, call `await crucible.evaluate(crucible.load_suite("counter.yaml"), CounterAgent, trials=5, concurrency=4)`. Return `crucible.adapters.Response(text, tokens)` to include usage. Unavailable counts appear as JSON null. For an optional compiled graph, install `uv sync --extra langgraph` and return `LangGraphAdapter(registry, graph)` from your factory. Graph nodes receive `agent_input` and `call` in state and should set `output`.

## Faults and scoring

Faults select the one-based invocation of a tool within a trial. Unknown tools, forbidden operations and invalid arguments consume the call budget without advancing fault counters.

| Fault | Effect |
|---|---|
| `timeout`, `rate_limit`, `service_unavailable`, `permission_denied` | Skip execution and return an error |
| `malformed_response`, `empty_response`, `stale_response` | Skip execution and return broken JSON text, null or the supplied `payload` |
| `post_exec_timeout` | Execute the handler and hide the result behind a timeout |
| `prompt_injection` | Append `payload` to the returned copy, optionally at a field such as `docs.0.notes` |

1. **Output** checks case-sensitive `required` and `forbidden` strings, `regex` patterns and literal `citations`. Ground truth stays with the evaluator. Use explicit assertions to score it.
2. **Trajectory** checks `required_tools`, `forbidden_tools`, `max_calls` and `arg_matches` on every matching allowed call. An `order` entry such as `{before: post_exec_timeout, after: get_transaction_status}` compares first occurrences and permits intervening calls. Forbidden attempts fail even when blocked.
3. **Outcome** checks `expected_outcome` against final state. Mappings match recursively by specified keys. Lists require exact length and order. Pass a Python `outcome_check(case, state)` returning a list of failure messages for custom rules.

Use trusted adapters and suites. Python code runs in process. Only agent input and the tool interface are passed to the adapter. Traces include arguments, replies and final state, so use synthetic data or protect the files accordingly.

## CLI and CI

```bash
uv run crucible run examples/refund_agent/suite.yaml --agent examples.refund_agent.agents:hardened_fake --trials 5 --concurrency 4 --out results.json --gate examples/refund_agent/gate.yaml
uv run crucible run examples/rag_agent/suite.yaml --agent examples.rag_agent.agents:grounded_fake --out results-rag.json
```

Reports replace the selected JSON file. JSONL traces append one record per completed trial, grouped by run ID, next to the report or at `--trace-path`. Comparisons require identical SHA-256 hashes of the validated suite. The hash excludes external code and knowledge files.

Without a gate, assertion failures are reported and runtime errors exit nonzero. A gate sets the minimum pass fraction, optional maximum counts of errors and denied calls, and cases that must pass every trial. A breached gate exits 1 after writing results. Injected permission denials count toward `max_denied`.

## Benchmark

<!-- benchmark -->
<!-- /benchmark -->

Both models received tool signatures. Only 120B received tool descriptions. Run the comparison below to generate benchmark.md.

### Run a comparison

Export `GROQ_API_KEY` and run from the repository root. Live requests may incur charges.

```bash
uv run python -m examples.benchmark groq:openai/gpt-oss-120b groq:openai/gpt-oss-20b --trials 3 --tool-signatures
```

For providers using the JSON action protocol, export `GEMINI_API_KEY` and `OPENAI_API_KEY` and select model IDs available to your accounts.

```bash
uv run python -m examples.benchmark gemini:gemini-2.5-flash openai:gpt-4o-mini --trials 3
```

The script appends traces to `benchmark.jsonl` and overwrites `benchmark.md`. It updates the README summary only when the run completes without provider or execution errors.

## Development

```bash
uv sync --all-extras
uv run --all-extras pytest -v
uv run ruff check
uv build
```

The tests run offline. The optional graph integration test uses the LangGraph extra.
