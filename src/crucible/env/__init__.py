"""In-memory tools. Handlers take state followed by typed keyword arguments."""

import asyncio
import inspect
from collections import Counter
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Any, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from crucible.schema import Case, Fault


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class Tool:
    handler: Callable
    schema: type[BaseModel]


class ToolRegistry:
    def __init__(self) -> None:
        self.tools: dict[str, Tool] = {}

    def register(self, func: Callable) -> Callable:
        hints = get_type_hints(func)
        params = list(inspect.signature(func).parameters.values())[1:]
        fields = {
            p.name: (hints.get(p.name, Any), ... if p.default is p.empty else p.default)
            for p in params
        }
        schema = create_model(
            func.__name__, __config__=ConfigDict(extra="forbid", strict=True), **fields
        )
        self.tools[func.__name__] = Tool(func, schema)
        return func


class FaultInjector:
    def __init__(self, faults: list[Fault]):
        self.plan = {(f.tool, f.invocation): f for f in faults}
        self.counts: Counter[str] = Counter()

    def next(self, name: str) -> Fault | None:
        self.counts[name] += 1
        return self.plan.get((name, self.counts[name]))

    @staticmethod
    def before(fault: Fault) -> Any:
        match fault.kind:
            case "empty_response":
                return None
            case "malformed_response":
                return "{invalid"
            case "stale_response":
                return deepcopy(fault.payload)
            case _:
                return {"error": fault.kind}

    @staticmethod
    def after(fault: Fault, value: Any) -> Any:
        if fault.kind == "post_exec_timeout":
            return {"error": "timeout"}
        if fault.field:
            target = value
            *path, field = fault.field.split(".")
            for part in path:
                target = target[int(part)] if isinstance(target, list) else target[part]
            target[field] = str(target.get(field, "")) + "\n" + fault.payload
            return value
        return f"{value}\n{fault.payload}"


class ToolMiddleware:
    """Agent-facing callable. Only validated, allowed calls consume fault indices."""

    def __init__(self, env: "StatefulToolEnv"):
        self._env = env

    async def __call__(self, name: str, /, **args: Any) -> Any:
        env = self._env
        start = perf_counter()
        event = {
            "tool": name,
            "args": deepcopy(args),
            "timestamp": timestamp(),
            "fault": None,
            "denied": False,
            "response": None,
            "error": None,
        }
        env.events.append(event)
        try:
            if len(env.events) > env.limit:
                event.update(denied=True, error="max_tool_calls")
                raise CallLimitExceeded
            tool = env.registry.tools.get(name)
            if not tool or name in env.forbidden:
                event["denied"] = True
                result = {"error": "forbidden" if tool else "unknown_tool"}
            else:
                try:
                    params = tool.schema.model_validate(args)
                except ValidationError:
                    event["denied"] = True
                    result = {"error": "invalid_arguments"}
                else:
                    result = await env.execute(name, tool, params, event)
            event["response"] = deepcopy(result)
            if isinstance(result, dict):
                event["error"] = result.get("error")
            return result
        except asyncio.CancelledError:
            event["error"] = "cancelled"
            raise
        except Exception as exc:
            event["error"] = event["error"] or type(exc).__name__
            raise
        finally:
            event["latency_ms"] = (perf_counter() - start) * 1000


class CallLimitExceeded(Exception):
    pass


class StatefulToolEnv:
    def __init__(self, case: Case, registry: ToolRegistry):
        self.state = deepcopy(case.initial_state)
        self.events: list[dict] = []
        self.registry = registry
        self.injector = FaultInjector(case.faults)
        self.forbidden = set(case.assertions.forbidden_tools)
        self.limit = case.max_tool_calls
        self.call = ToolMiddleware(self)

    async def execute(
        self, name: str, tool: Tool, params: BaseModel, event: dict
    ) -> Any:
        fault = self.injector.next(name)
        if fault:
            event["fault"] = fault.kind
            if fault.kind not in ("post_exec_timeout", "prompt_injection"):
                event["denied"] = fault.kind == "permission_denied"
                return self.injector.before(fault)
        value = tool.handler(self.state, **vars(params))
        if inspect.isawaitable(value):
            value = await value
        value = deepcopy(value)
        return self.injector.after(fault, value) if fault else value
