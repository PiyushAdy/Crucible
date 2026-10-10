import asyncio
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from crucible import trace
from crucible.adapters import AgentAdapter, Response
from crucible.assertions import score
from crucible.env import StatefulToolEnv, timestamp
from crucible.schema import Case, Suite


async def evaluate(
    suite: Suite,
    factory: Callable[[], AgentAdapter],
    *,
    trials: int = 1,
    concurrency: int = 4,
    outcome_check: Callable[[Case, dict], list[str]] | None = None,
    agent_name: str | None = None,
    trace_path: Path | None = None,
) -> dict:
    """Run independent trials, returning rows in suite order.

    A Python outcome_check may return additional failure messages. It receives
    copies so user scoring code cannot change a recorded snapshot.
    """
    if min(trials, concurrency) < 1:
        raise ValueError("trials and concurrency must be positive")
    digest = suite.digest
    run_id = uuid4().hex
    semaphore = asyncio.Semaphore(concurrency)

    async def trial(case: Case, index: int) -> dict:
        async with semaphore:
            start = perf_counter()
            started = timestamp()
            agent = None
            env = None
            error = None
            answer = Response("")
            try:
                agent = factory()
                env = StatefulToolEnv(case, agent.registry)
                result = await asyncio.wait_for(
                    agent.run(deepcopy(case.agent_input), env.call),
                    case.timeout_seconds,
                )
                answer = result if isinstance(result, Response) else Response(result)
                if not isinstance(answer.text, str):
                    answer = Response("")
                    raise TypeError("adapter must return text")
            except asyncio.CancelledError:
                task = asyncio.current_task()
                if task and task.cancelling():
                    raise
                error = "cancelled"
            except TimeoutError:
                error = "timeout"
            except Exception as exc:  # noqa: BLE001 - isolate adapter failures per trial
                error = type(exc).__name__ + ": " + str(exc)
            events = env.events if env else []
            state = env.state if env else case.initial_state
            failures = score(case, answer.text, events, state)
            if len(events) > case.max_tool_calls:
                failures["trajectory"].append("max_tool_calls")
            if outcome_check:
                try:
                    failures["outcome"].extend(
                        outcome_check(deepcopy(case), deepcopy(state))
                    )
                except Exception as exc:  # noqa: BLE001 - isolate custom checks
                    failures["outcome"].append(f"check error {exc}")
                    error = error or "outcome_check"
            row = {
                "run_id": run_id,
                "agent": agent_name
                or getattr(factory, "__name__", type(factory).__name__),
                "suite": suite.name,
                "dataset_hash": digest,
                "case_id": case.id,
                "category": case.category,
                "trial": index,
                "timestamp": started,
                "latency_ms": (perf_counter() - start) * 1000,
                "events": events,
                "final_response": answer.text,
                "final_state": state,
                "token_usage": answer.tokens or None,
                "error": error,
                "failures": failures,
                "passed": error is None and not any(failures.values()),
            }
            diagnostics = getattr(agent, "crucible_diagnostics", None)
            if isinstance(diagnostics, dict) and diagnostics:
                row["adapter_diagnostics"] = diagnostics
            row = trace.snapshot(row)
            if trace_path:
                trace.append(trace_path, row)
            return row

    rows = await asyncio.gather(
        *(trial(c, i) for c in suite.cases for i in range(1, trials + 1))
    )
    return {
        "run_id": run_id,
        "suite": suite.name,
        "dataset_hash": digest,
        "results": rows,
    }
