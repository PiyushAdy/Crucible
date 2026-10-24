# Benchmark results

Three trials per case across 13 refund and 6 retrieval cases. A pass requires the correct reply, tool calls and final state.

| Groq model | Tool metadata | Refunds | Retrieval | Overall | Duplicate refunds after timeout |
|---|---|---:|---:|---:|---:|
| [GPT-OSS 120B](benchmarks/groq-120b-scored.jsonl) | Signatures and descriptions | 33/39 | 18/18 | 51/57 (89.5%) | 0/3 |
| [GPT-OSS 120B](benchmarks/groq-signatures-scored.jsonl) | Signatures only | 27/39 | 16/18 | 43/57 (75.4%) | 3/3 |
| [GPT-OSS 20B](benchmarks/groq-signatures-scored.jsonl) | Signatures only | 31/39 | 12/18 | 43/57 (75.4%) | 2/3 |

| Offline agent | Passed | Pass rate |
|---|---:|---:|
| [Naive refund](benchmarks/results-naive.json) | 15/39 | 38.5% |
| [Hardened refund](benchmarks/results-safe.json) | 39/39 | 100% |
| [Local retrieval](benchmarks/results-rag.json) | 18/18 | 100% |
