import asyncio

import pytest

from crucible import evaluate, trace
from crucible.adapters import DeterministicFakeAgent, Response
from crucible.env import ToolRegistry
from crucible.schema import Case, Suite


def suite(**kwargs):
    return Suite(
        name="demo", cases=[Case(id="one", agent_input={"prompt": "hello"}, **kwargs)]
    )


def test_concurrent_isolation_and_bounds(tmp_path):
    active = peak = 0
    registry = ToolRegistry()

    @registry.register
    async def append(state: dict, item: int) -> list:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        state["nested"]["items"].append(item)
        await asyncio.sleep(0.001)
        active -= 1
        return state["nested"]["items"]

    data = suite(
        initial_state={"nested": {"items": []}},
        expected_outcome={"nested": {"items": [5]}},
    )
    path = tmp_path / "trace.jsonl"

    def factory():
        return DeterministicFakeAgent(registry, [("append", {"item": 5})])

    report = asyncio.run(
        evaluate(data, factory, trials=20, concurrency=3, trace_path=path)
    )
    assert peak == 3
    assert data.cases[0].initial_state["nested"]["items"] == []
    rows = list(trace.read(path, "one"))
    assert not list(trace.read(path, "other"))
    assert len(rows) == 20
    assert {r["trial"] for r in rows} == set(range(1, 21))
    for r in rows:
        assert r["passed"] and r["run_id"] == report["run_id"]
        assert r["token_usage"] is None
        assert r["events"][0]["response"] == [5]
        assert r["timestamp"] and r["latency_ms"] > 0
        assert r["dataset_hash"] == data.digest


def test_input_separation_and_token_usage():
    data = suite(ground_truth="hidden", expected_outcome={"secret": True})

    class Spy(DeterministicFakeAgent):
        async def run(self, agent_input, call):
            assert agent_input == {"prompt": "hello"}
            agent_input.clear()
            return Response("answer", 7)

    result = asyncio.run(evaluate(data, lambda: Spy(ToolRegistry(), []), trials=3))
    for row in result["results"]:
        assert row["token_usage"] == 7
        assert row["failures"]["outcome"] == ["state.secret"]
        assert not row["passed"]
    assert data.cases[0].agent_input == {"prompt": "hello"}


def test_timeout_cancels_tool_and_preserves_siblings(tmp_path):
    registry = ToolRegistry()
    cancelled = []

    @registry.register
    async def work(state: dict):
        if state["mode"] == "crash":
            raise RuntimeError("broken")
        if state["mode"] == "slow":
            try:
                await asyncio.sleep(10)
            finally:
                cancelled.append(True)
        return "ok"

    data = Suite(
        name="demo",
        cases=[
            Case(
                id=mode,
                agent_input="",
                initial_state={"mode": mode},
                timeout_seconds=0.05,
            )
            for mode in ("ok", "slow", "crash")
        ],
    )
    path = tmp_path / "events.jsonl"

    def factory():
        return DeterministicFakeAgent(registry, [("work", {})])

    ok, slow, crash = asyncio.run(evaluate(data, factory, trace_path=path))["results"]
    assert ok["passed"]
    assert cancelled == [True] and slow["error"] == "timeout"
    assert slow["events"][0]["error"] == "cancelled"
    assert "broken" in crash["error"]
    assert len(list(trace.read(path))) == 3


def test_budget_exceeded_stops_agent():
    data = suite(max_tool_calls=1)

    def factory():
        return DeterministicFakeAgent(ToolRegistry(), [("missing", {})] * 5)

    row = asyncio.run(evaluate(data, factory))["results"][0]
    assert not row["passed"]
    assert len(row["events"]) == 2
    assert row["events"][-1]["error"] == "max_tool_calls"


@pytest.mark.parametrize("options", [{"trials": 0}, {"concurrency": 0}])
def test_invalid_limits(options):
    with pytest.raises(ValueError):
        asyncio.run(evaluate(suite(), lambda: None, **options))


def test_factory_error_is_local():
    attempts = iter([True, False])

    def factory():
        if next(attempts):
            raise ValueError("bad config")
        return DeterministicFakeAgent(ToolRegistry(), [])

    first, second = asyncio.run(evaluate(suite(), factory, trials=2))["results"]
    assert first["error"] and second["passed"]


def test_custom_outcome_check_is_isolated():
    def check(case, state):
        assert case.ground_truth == 42
        state["changed"] = True
        return ["missing proof"]

    data = suite(ground_truth=42)
    result = asyncio.run(
        evaluate(
            data,
            lambda: DeterministicFakeAgent(ToolRegistry(), []),
            outcome_check=check,
        )
    )
    row = result["results"][0]
    assert row["final_state"] == {}
    assert row["failures"]["outcome"] == ["missing proof"]
    assert not row["passed"]


def test_cancelled_adapter_is_local():
    class Cancel(DeterministicFakeAgent):
        async def run(self, agent_input, call):
            raise asyncio.CancelledError

    registry = ToolRegistry()
    agents = iter([Cancel(registry, []), DeterministicFakeAgent(registry, [])])
    first, last = asyncio.run(evaluate(suite(), lambda: next(agents), trials=2))[
        "results"
    ]
    assert first["error"] == "cancelled"
    assert last["passed"]


def test_external_cancellation_propagates():
    async def scenario():
        registry = ToolRegistry()
        started = asyncio.Event()

        @registry.register
        async def wait(state: dict):
            started.set()
            await asyncio.sleep(10)

        task = asyncio.create_task(
            evaluate(suite(), lambda: DeterministicFakeAgent(registry, [("wait", {})]))
        )
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


def test_bad_trace_value_preserves_other_trials(tmp_path):
    registry = ToolRegistry()

    @registry.register
    def read(state: dict):
        return object() if state["bad"] else 1

    data = Suite(
        name="demo",
        cases=[
            Case(id=str(i), agent_input="", initial_state={"bad": i == 0})
            for i in range(2)
        ],
    )
    path = tmp_path / "trace.jsonl"

    def factory():
        return DeterministicFakeAgent(registry, [("read", {})])

    report = asyncio.run(evaluate(data, factory, trace_path=path))
    bad, ok = report["results"]
    assert not bad["passed"] and "Invalid trace data" in bad["error"]
    assert ok["passed"]
    assert len(list(trace.read(path))) == 2
