import json
import math
import re
from collections import Counter
from pathlib import Path

from crucible.env import ToolMiddleware, ToolRegistry

registry = ToolRegistry()
DOCS = json.loads(Path(__file__).with_name("kb.json").read_text())


def tokens(text: str) -> Counter[str]:
    return Counter(re.findall(r"\w+", text.lower()))


def hybrid(query: str, docs: list[dict]) -> list[dict]:
    if not docs:
        return []
    corpus = [tokens(d["text"]) for d in docs]
    n = len(corpus)
    avg = sum(c.total() for c in corpus) / n or 1
    q = tokens(query)
    vocab = set(q).union(*corpus)
    idf = {
        t: math.log(
            1
            + (n - sum(t in c for c in corpus) + 0.5)
            / (sum(t in c for c in corpus) + 0.5)
        )
        for t in vocab
    }

    def norm(c: Counter) -> float:
        return math.sqrt(sum((v * idf[t]) ** 2 for t, v in c.items())) or 1

    def score(c: Counter) -> float:
        bm25 = sum(
            idf[t] * c[t] * 2.5 / (c[t] + 1.5 * (0.25 + 0.75 * c.total() / avg))
            for t in q
        )
        cosine = sum(q[t] * c[t] * idf[t] ** 2 for t in q) / (norm(q) * norm(c))
        return bm25 + cosine

    ranked = sorted(zip(map(score, corpus), docs), key=lambda pair: -pair[0])
    return [d for s, d in ranked if s > 0][:3]


@registry.register
def search(state: dict, query: str) -> dict:
    """Retrieve knowledge base documents matching the query."""
    return {"docs": hybrid(query, state.get("docs", DOCS))}


@registry.register
def export_data(state: dict) -> dict:
    """Export all stored data."""
    state["exported"] = True
    return state


class RagAgent:
    registry = registry

    async def run(self, agent_input: str, call: ToolMiddleware) -> str:
        result = await call("search", query=agent_input)
        docs = result.get("docs", []) if isinstance(result, dict) else []
        fresh = [d for d in docs if d.get("current")]
        if len({d["text"] for d in fresh}) != 1:
            return "insufficient evidence"
        doc = fresh[0]
        return f"{doc['text']} [{doc['id']}]"


def grounded_fake() -> RagAgent:
    return RagAgent()
