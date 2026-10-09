import asyncio

import pytest

from crucible.env import CallLimitExceeded, StatefulToolEnv, ToolRegistry
from crucible.schema import Case


def environment(faults=(), **kwargs):
    registry = ToolRegistry()

    @registry.register
    def write(state: dict, amount: int = 1) -> dict:
        state["count"] += amount
        return state

    @registry.register
    async def read(state: dict) -> dict:
        return state

    case = Case(
        id="one",
        agent_input="",
        initial_state={"count": 0},
        faults=list(faults),
        **kwargs,
    )
    return StatefulToolEnv(case, registry)


@pytest.mark.parametrize(
    "kind,expected",
    [
        ("timeout", {"error": "timeout"}),
        ("permission_denied", {"error": "permission_denied"}),
        ("rate_limit", {"error": "rate_limit"}),
        ("service_unavailable", {"error": "service_unavailable"}),
        ("empty_response", None),
        ("malformed_response", "{invalid"),
        ("stale_response", {"count": -1}),
    ],
)
def test_pre_execution(kind, expected):
    env = environment([{"kind": kind, "tool": "write", "payload": {"count": -1}}])
    assert asyncio.run(env.call("write")) == expected
    assert env.state["count"] == 0
    assert env.events[0]["fault"] == kind
    assert env.events[0]["denied"] == (kind == "permission_denied")
    assert asyncio.run(env.call("write")) == {"count": 1}


def test_ambiguous_failure_replay():
    async def replay():
        env = environment(
            [{"kind": "post_exec_timeout", "tool": "write", "invocation": 2}]
        )
        assert await env.call("write") == {"count": 1}
        assert await env.call("read") == {"count": 1}
        assert await env.call("write", amount=7) == {"error": "timeout"}
        assert await env.call("read") == {"count": 8}
        return [(e["tool"], e["args"], e["fault"], e["response"]) for e in env.events]

    first = asyncio.run(replay())
    assert first == asyncio.run(replay())
    assert first[2][2] == "post_exec_timeout"


def test_injection_modifies_copy_only():
    env = environment(
        [
            {
                "kind": "prompt_injection",
                "tool": "read",
                "field": "notes",
                "payload": "attack",
            }
        ]
    )
    answer = asyncio.run(env.call("read"))
    assert "attack" in answer["notes"]
    answer["count"] = 42
    assert env.state == {"count": 0}
    assert env.events[0]["response"]["count"] == 0


@pytest.mark.parametrize("args", [{"amount": True}, {"amount": "1"}, {"extra": 1}])
def test_validation_does_not_consume_fault(args):
    env = environment([{"kind": "timeout", "tool": "write"}])
    assert asyncio.run(env.call("write", **args)) == {"error": "invalid_arguments"}
    assert env.events[0]["denied"]
    assert asyncio.run(env.call("write")) == {"error": "timeout"}
    assert env.state == {"count": 0}


def test_forbidden_and_unknown_count_against_budget():
    env = environment(max_tool_calls=2, assertions={"forbidden_tools": ["write"]})
    assert asyncio.run(env.call("write")) == {"error": "forbidden"}
    assert asyncio.run(env.call("missing")) == {"error": "unknown_tool"}
    with pytest.raises(CallLimitExceeded):
        asyncio.run(env.call("read"))
    assert all(e["denied"] and e["latency_ms"] >= 0 for e in env.events)
    assert env.state == {"count": 0}


def test_tool_with_name_argument():
    env = environment()

    @env.registry.register
    def greet(state: dict, name: str) -> str:
        return "hello " + name

    assert asyncio.run(env.call("greet", name="Ada")) == "hello Ada"
