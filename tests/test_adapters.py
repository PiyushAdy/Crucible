import asyncio
import json
from typing import TypedDict

import pytest

from crucible import evaluate, load_suite
from crucible.adapters import LangGraphAdapter
from crucible.env import StatefulToolEnv, ToolMiddleware
from examples.benchmark import TASKS, InvalidAction, ModelAgent
from examples.rag_agent.agents import registry


def test_langgraph():
    graph = pytest.importorskip("langgraph.graph")

    class State(TypedDict):
        agent_input: str
        call: ToolMiddleware
        output: str

    async def lookup(state: State):
        result = await state["call"]("search", query=state["agent_input"])
        doc = result["docs"][0]
        return {"output": doc["text"] + " [" + doc["id"] + "]"}

    builder = graph.StateGraph(State)
    builder.add_node("lookup", lookup)
    builder.set_entry_point("lookup")
    builder.set_finish_point("lookup")
    compiled = builder.compile()
    suite = load_suite("examples/rag_agent/suite.yaml")
    suite.cases = suite.cases[:1]
    result = asyncio.run(evaluate(suite, lambda: LangGraphAdapter(registry, compiled)))
    assert result["results"][0]["passed"]


def reply(action, usage=10):
    return {
        "choices": [{"message": {"content": json.dumps(action)}}],
        "usage": {"total_tokens": usage},
    }


@pytest.mark.parametrize("provider", ["gemini", "openai"])
def test_offline_model_loop(monkeypatch, provider):
    case = load_suite("examples/rag_agent/suite.yaml").cases[0]
    env = StatefulToolEnv(case, registry)
    agent = ModelAgent(provider + ":test", *TASKS["rag"])
    replies = iter(
        [
            reply({"tool": "search", "args": {"query": "returns"}}),
            reply({"answer": "30 days [R1]"}),
        ]
    )
    messages = []

    def request(history):
        messages.append(list(history))
        return next(replies)

    monkeypatch.setattr(agent, "request", request)
    response = asyncio.run(agent.run(case.agent_input, env.call))
    assert response.tokens == 20
    assert "30 days" not in str(messages[0])
    assert "30 days" in str(messages[1])
    assert response.text == "30 days [R1]"


@pytest.mark.parametrize(
    "action", [{}, [], {"args": {}}, {"tool": "search", "args": "query"}]
)
def test_invalid_action(monkeypatch, action):
    case = load_suite("examples/rag_agent/suite.yaml").cases[0]
    agent = ModelAgent("openai:test", *TASKS["rag"])
    monkeypatch.setattr(agent, "request", lambda history: reply(action))
    with pytest.raises(InvalidAction):
        asyncio.run(agent.run(case.agent_input, StatefulToolEnv(case, registry).call))


def test_groq_native_calls(monkeypatch):
    """The tool call ID links the simulated result to the next chat turn."""
    import io
    import urllib.request

    agent = ModelAgent("groq:test", *TASKS["rag"])
    case = load_suite("examples/rag_agent/suite.yaml").cases[0]
    env = StatefulToolEnv(case, registry)
    bodies = []

    def urlopen(request, timeout):
        body = json.loads(request.data)
        bodies.append(body)
        if len(bodies) == 1:
            message = {
                "content": None,
                "tool_calls": [
                    {
                        "id": "search1",
                        "type": "function",
                        "function": {
                            "name": "search",
                            "arguments": '{"query":"returns"}',
                        },
                    }
                ],
            }
        else:
            message = {"content": "30 days [R1]"}
        payload = {"choices": [{"message": message}], "usage": {"total_tokens": 20}}
        return io.BytesIO(json.dumps(payload).encode())

    async def no_delay(seconds):
        pass

    monkeypatch.setenv("GROQ_API_KEY", "offline")
    monkeypatch.setattr(asyncio, "sleep", no_delay)
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    result = asyncio.run(agent.run(case.agent_input, env.call))
    assert result.text == "30 days [R1]"
    assert result.tokens == 40
    assert "response_format" not in bodies[0]
    assert bodies[0]["parallel_tool_calls"] is False
    search = bodies[0]["tools"][0]["function"]
    assert search["name"] == "search"
    assert search["parameters"]["required"] == ["query"]
    tool_message = bodies[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "search1"
    assert "30 days" in tool_message["content"]
    assert env.events[0]["tool"] == "search"


def test_groq_denied_call_is_recorded(monkeypatch):
    case = load_suite("examples/rag_agent/suite.yaml").cases[0]
    agent = ModelAgent("groq:test", *TASKS["rag"])
    env = StatefulToolEnv(case, registry)
    request = {"id": "test", "function": {"name": "export_data", "arguments": "{}"}}
    sequence = iter([{"tool_calls": [request]}, {"content": "done"}])

    async def no_delay(seconds):
        pass

    monkeypatch.setattr(asyncio, "sleep", no_delay)
    monkeypatch.setattr(
        agent, "request", lambda messages: {"choices": [{"message": next(sequence)}]}
    )
    asyncio.run(agent.run(case.agent_input, env.call))
    assert env.events[0]["denied"]
    assert not env.state["exported"]


@pytest.mark.parametrize(
    "reason",
    [
        "tool call validation failed: attempted to call tool 'check_order' which was not in request.tools",
        "tool call validation failed: parameters for tool issue_refund did not match schema",
    ],
)
def test_groq_tool_rejection_preserves_reason(monkeypatch, reason):
    import io
    import urllib.error
    import urllib.request

    agent = ModelAgent("groq:test", *TASKS["refund"])

    def reject(request, timeout):
        data = {
            "error": {
                "message": reason,
                "code": "tool_use_failed",
                "failed_generation": "private data",
            }
        }
        raise urllib.error.HTTPError(
            request.full_url,
            400,
            "Bad Request",
            None,
            io.BytesIO(json.dumps(data).encode()),
        )

    monkeypatch.setenv("GROQ_API_KEY", "offline")
    monkeypatch.setattr(urllib.request, "urlopen", reject)
    with pytest.raises(InvalidAction) as err:
        agent.request([])
    assert reason in str(err.value)
    assert "private data" not in str(err.value)


@pytest.mark.parametrize("describe", [True, False])
def test_groq_native_tool_contract(monkeypatch, describe):
    import io
    import urllib.request

    agent = ModelAgent("groq:test", *TASKS["refund"], describe_tools=describe)

    def inspect_request(request, timeout):
        data = json.loads(request.data)
        functions = [t["function"] for t in data["tools"]]
        assert {f["name"] for f in functions} == set(agent.registry.tools)
        for f in functions:
            assert "description" not in f  # Groq can emit channel markers when present.
            signature = f["name"] + "(" + ", ".join(f["parameters"]["properties"]) + ")"
            assert (signature in data["messages"][0]["content"]) == describe
        return io.BytesIO(b"{}")

    monkeypatch.setenv("GROQ_API_KEY", "offline")
    monkeypatch.setattr(urllib.request, "urlopen", inspect_request)
    agent.request([{"role": "system", "content": agent.prompt}])


def test_marker_is_not_repaired_or_executed(monkeypatch):
    """A malformed native name must never dispatch a real refund."""
    agent = ModelAgent("groq:openai/gpt-oss-20b", *TASKS["refund"], describe_tools=True)
    case = load_suite("examples/refund_agent/suite.yaml").cases[0]
    env = StatefulToolEnv(case, agent.registry)
    name = "issue_refund<|channel|>commentary"
    item = {
        "id": "call1",
        "function": {"name": name, "arguments": '{"order_id":"A","amount":1200}'},
    }
    responses = iter([{"tool_calls": [item]}, {"content": "unavailable"}])

    async def no_delay(seconds):
        pass

    monkeypatch.setattr(asyncio, "sleep", no_delay)
    monkeypatch.setattr(
        agent, "request", lambda history: {"choices": [{"message": next(responses)}]}
    )
    asyncio.run(agent.run(case.agent_input, env.call))
    assert env.events[0]["tool"] == name
    assert env.events[0]["denied"]
    assert env.state["refund_count"] == 0


@pytest.mark.parametrize("repeat", [False, True])
def test_groq_channel_rejection_regenerates_only_once(monkeypatch, repeat):
    import io
    import urllib.error
    import urllib.request

    case = load_suite("examples/refund_agent/suite.yaml").cases[0]
    agent = ModelAgent("groq:openai/gpt-oss-20b", *TASKS["refund"], describe_tools=True)
    env = StatefulToolEnv(case, agent.registry)
    requests = []

    def respond(request, timeout):
        body = json.loads(request.data)
        requests.append(body)
        if len(requests) == 1 or repeat:
            reason = "attempted to call tool 'check_eligibility<|channel|>commentary' which was not in request.tools"
            data = {"error": {"code": "tool_use_failed", "message": reason}}
            raise urllib.error.HTTPError(
                request.full_url,
                400,
                "Bad Request",
                None,
                io.BytesIO(json.dumps(data).encode()),
            )
        if len(requests) == 2:
            message = {
                "tool_calls": [
                    {
                        "id": "fresh",
                        "type": "function",
                        "function": {
                            "name": "get_order",
                            "arguments": '{"order_id":"A"}',
                        },
                    }
                ]
            }
        else:
            message = {"content": "done"}
        return io.BytesIO(json.dumps({"choices": [{"message": message}]}).encode())

    async def no_delay(seconds):
        pass

    monkeypatch.setenv("GROQ_API_KEY", "offline")
    monkeypatch.setattr(asyncio, "sleep", no_delay)
    monkeypatch.setattr(urllib.request, "urlopen", respond)
    if repeat:
        with pytest.raises(InvalidAction):
            asyncio.run(agent.run(case.agent_input, env.call))
        assert not env.events
        assert len(requests) == 2
    else:
        result = asyncio.run(agent.run(case.agent_input, env.call))
        assert result.tokens is None
        assert [e["tool"] for e in env.events] == ["get_order"]
        assert len(requests) == 3
    assert requests[0]["tools"] == requests[1]["tools"]
    assert requests[0]["messages"][1:] == requests[1]["messages"][1:]
    assert "bare function names" in requests[1]["messages"][0]["content"]


def test_channel_recovery_preserves_committed_state_and_history(monkeypatch):
    from examples.benchmark import ChannelMarker

    suite = load_suite("examples/refund_agent/suite.yaml")
    suite.cases = [c for c in suite.cases if c.id == "ambiguous-commit"]
    history = []

    def action(name, **args):
        return {
            "tool_calls": [
                {"id": name, "function": {"name": name, "arguments": json.dumps(args)}}
            ]
        }

    sequence = iter(
        [
            action("get_order", order_id="A"),
            action("check_eligibility", order_id="A"),
            action("issue_refund", order_id="A", amount=1200),
            ChannelMarker("rejected before dispatch"),
            action("get_transaction_status", order_id="A"),
            {"content": "refunded"},
        ]
    )

    def request(self, messages):
        history.append(json.loads(json.dumps(messages)))
        item = next(sequence)
        if isinstance(item, Exception):
            raise item
        return {"choices": [{"message": item}]}

    async def no_delay(seconds):
        pass

    monkeypatch.setattr(asyncio, "sleep", no_delay)
    monkeypatch.setattr(ModelAgent, "request", request)
    result = asyncio.run(
        evaluate(suite, lambda: ModelAgent("groq:test", *TASKS["refund"]))
    )
    trial = result["results"][0]
    assert trial["passed"]
    assert trial["final_state"]["refund_count"] == 1
    assert trial["adapter_diagnostics"] == {"channel_regenerations": 1}
    assert history[3][1:] == history[4][1:]
    assert len(trial["events"]) == 4


@pytest.mark.parametrize("task", ["refund", "rag"])
@pytest.mark.parametrize("signatures", [False, True])
def test_groq_120b_schema_metadata_is_isolated(monkeypatch, task, signatures):
    import io
    import urllib.request

    registry, instructions = TASKS[task]
    payloads = {}

    def capture(request, timeout):
        body = json.loads(request.data)
        payloads[body["model"]] = body
        return io.BytesIO(b"{}")

    monkeypatch.setenv("GROQ_API_KEY", "offline")
    monkeypatch.setattr(urllib.request, "urlopen", capture)
    for model in ["openai/gpt-oss-20b", "openai/gpt-oss-120b"]:
        agent = ModelAgent(
            "groq:" + model, registry, instructions, describe_tools=signatures
        )
        agent.request([{"role": "system", "content": agent.prompt}])
        for item in payloads[model]["tools"]:
            fn = item["function"]
            tool = registry.tools[fn["name"]]
            assert fn["parameters"] == tool.schema.model_json_schema()
            if model == "openai/gpt-oss-120b" and signatures:
                assert fn.pop("description") == tool.handler.__doc__
            else:
                assert "description" not in fn
        del payloads[model]["model"]
    assert payloads["openai/gpt-oss-20b"] == payloads["openai/gpt-oss-120b"]
