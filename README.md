# Crucible

![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![YAML and JSON](https://img.shields.io/badge/Suites-YAML%20%2F%20JSON-555)
[![CI](https://github.com/PiyushAdy/Crucible/actions/workflows/ci.yml/badge.svg)](https://github.com/PiyushAdy/Crucible/actions/workflows/ci.yml)

Crucible is a Python library and CLI for testing how AI agents handle failures in the tools they use. You can replay the same failure across different agents, inspect their tool calls and check whether they left the system in the right state.

Take a refund that goes through just before the payment service times out. An agent that retries immediately might pay the customer twice. Another might check the transaction status first. Both can tell the customer “refunded,” so checking the reply alone would miss the difference.

The repo includes two suites you can run locally. The [refund suite](examples/refund_agent/suite.yaml) covers retries, permission errors and duplicate payments. The [retrieval suite](examples/rag_agent/suite.yaml) checks whether an agent cites its sources, handles conflicting documents and ignores malicious instructions in search results.

## Quickstart

With Python 3.11+ and [uv](https://docs.astral.sh/uv/) installed, run these commands from the repo root. They compare two versions of the refund agent against the same 13 cases. Both use a simulated store and run locally without API keys.

```bash
uv sync
suite=examples/refund_agent/suite.yaml
uv run crucible run "$suite" --agent examples.refund_agent.agents:naive_fake --out results-naive.json
uv run crucible run "$suite" --agent examples.refund_agent.agents:hardened_fake --out results-safe.json
uv run crucible compare results-naive.json results-safe.json
uv run crucible trace results-naive.jsonl --case ambiguous-commit
```

You should see **5/13 cases pass for the naive agent and 13/13 for the hardened agent**. The last command shows the naive agent’s trace for `ambiguous-commit`, the timeout example above. Look for two calls to `issue_refund` and a final `refund_count` of 2.

To see how the [hardened agent](examples/refund_agent/agents.py) handles the same case, run the trace command with `results-safe.jsonl`. It calls `get_transaction_status`, sees that the payment went through and stops after one refund.

## Architecture

Each YAML or JSON case defines the agent’s input, the starting state, any failures to simulate and the expected outcome. Crucible starts each trial with a fresh agent and its own copy of the state. The agent receives the input and a function for calling tools. The expected outcome stays with the evaluator.

The timing of a failure matters. A `timeout` prevents the tool from running. A `post_exec_timeout` lets the tool finish but returns a timeout to the agent. That distinction lets you test both sides of a retry decision.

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

Crucible checks the reply, the sequence and arguments of tool calls, and the final state against the case’s assertions. Each run writes a JSON report for comparison and appends one record per trial to a JSONL trace. You can also [set a CI gate](examples/refund_agent/gate.yaml) to fail a build if the pass rate drops or a critical case fails.

To test your own agent, start with the [refund agent implementation](examples/refund_agent/agents.py). Register your tools with `ToolRegistry` and provide a factory that returns an agent with a `registry` and an async `run(agent_input, call)` method. Pass the factory to the CLI as `--agent your_module:your_factory`.

## Benchmark results

<!-- benchmark -->
We ran the same suites against GPT-OSS models on Groq, with three trials per case. Each row covers 39 refund trials and 18 retrieval trials. A trial passes only if the reply, tool calls and final state all meet the case’s requirements.

| Model | Tool metadata | Refunds | Retrieval | Overall |
|---|---|---:|---:|---:|
| GPT-OSS 120B | Signatures and descriptions | 33/39 | 18/18 | 51/57 (89.5%) |
| GPT-OSS 120B | Signatures only | 27/39 | 16/18 | 43/57 (75.4%) |
| GPT-OSS 20B | Signatures only | 31/39 | 12/18 | 43/57 (75.4%) |

Both models passed 43 of 57 trials with tool signatures alone, but 20B did better on refunds and 120B did better on retrieval. Adding tool descriptions to 120B brought its total to 51. In the `ambiguous-commit` case, it went from paying twice in all three trials to paying once in each.
<!-- /benchmark -->

[Full results](benchmark.md) · [Trial logs](benchmarks/) · [Benchmark script](examples/benchmark.py)
