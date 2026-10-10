from dataclasses import dataclass
from typing import Any, Protocol

from crucible.env import ToolMiddleware, ToolRegistry


@dataclass
class Response:
    text: str
    tokens: int | None = None


class AgentAdapter(Protocol):
    registry: ToolRegistry

    async def run(
        self, agent_input: str | dict, call: ToolMiddleware
    ) -> str | Response: ...


@dataclass
class DeterministicFakeAgent:
    registry: ToolRegistry
    steps: list[tuple[str, dict]]
    answer: str = "done"

    async def run(self, agent_input: str | dict, call: ToolMiddleware) -> str:
        for name, args in self.steps:
            await call(name, **args)
        return self.answer


@dataclass
class LangGraphAdapter:
    """Pass a compiled graph that routes tool nodes through state['call']."""

    registry: ToolRegistry
    graph: Any

    async def run(self, agent_input: str | dict, call: ToolMiddleware) -> str:
        state = await self.graph.ainvoke({"agent_input": agent_input, "call": call})
        return state["output"]
