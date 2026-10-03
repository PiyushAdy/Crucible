# Crucible

Crucible runs tool-using agents against repeatable failures and scores their replies, tool calls and final state. A refund agent can say “refunded” twice and sound right both times. Crucible checks what actually happened to the account.

- Python 3.11+, with Pydantic, PyYAML, Typer and Rich.
- Offline examples use an in-memory store and local BM25 plus TF-IDF cosine retrieval.
- Every trial starts with a fresh agent and a deep copy of its input and state.
