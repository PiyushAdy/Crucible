import asyncio
import importlib
import json
import sys
from collections.abc import Callable
from pathlib import Path

import typer
import yaml

from crucible import evaluate, load_suite, trace
from crucible.reporting import Gate, metrics, summary
from crucible.reporting import compare as comparison
from crucible.schema import Suite

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


def validated(path: Path) -> Suite:
    try:
        return load_suite(path)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc)) from exc


def resolve(agent: str) -> Callable:
    module, _, name = agent.partition(":")
    if str(Path.cwd()) not in sys.path:
        sys.path.append(str(Path.cwd()))
    try:
        factory = getattr(importlib.import_module(module), name)
        if not callable(factory):
            raise TypeError(agent)
        return factory
    except (ImportError, AttributeError, ValueError, TypeError) as exc:
        raise typer.BadParameter(f"Expected module:factory ({exc})") from exc


@app.command()
def validate(suite: Path) -> None:
    """Validate a suite and display its SHA-256 digest."""
    data = validated(suite)
    typer.echo(f"{data.name} · {len(data.cases)} cases · {data.digest}")


@app.command()
def run(
    suite: Path,
    agent: str = typer.Option(...),
    trials: int = typer.Option(1, min=1),
    concurrency: int = typer.Option(4, min=1),
    out: Path = Path("results.json"),
    gate: Path | None = None,
    trace_path: Path | None = None,
) -> None:
    """Evaluate an agent and write a report and sibling JSONL trace."""
    data = validated(suite)
    factory = resolve(agent)
    try:
        policy = Gate.model_validate(yaml.safe_load(gate.read_text())) if gate else None
    except (OSError, ValueError, yaml.YAMLError) as exc:
        raise typer.BadParameter(str(exc)) from exc
    trace_path = trace_path or out.with_suffix(".jsonl")
    inputs = {suite.resolve()}
    if gate:
        inputs.add(gate.resolve())
    if inputs.intersection({out.resolve(), trace_path.resolve()}):
        raise typer.BadParameter("Output paths must differ from suite and gate files")
    if out.resolve() == trace_path.resolve():
        raise typer.BadParameter("Use separate output and trace paths")
    report = asyncio.run(
        evaluate(
            data,
            factory,
            agent_name=agent,
            trials=trials,
            concurrency=concurrency,
            trace_path=trace_path,
        )
    )
    report.update(agent=agent, summary=metrics(report["results"]))
    out.write_text(json.dumps(report, indent=2) + "\n")
    summary(report)
    typer.echo(f"Report {out} · trace {trace_path}")
    if policy and (errors := policy.breaches(report)):
        typer.echo("Gate failed · " + ", ".join(errors), err=True)
        raise typer.Exit(1)
    if report["summary"]["errors"] and not policy:
        raise typer.Exit(1)


@app.command()
def compare(baseline: Path, candidate: Path, format: str = "markdown") -> None:
    """Compare pass rates on the same suite."""
    if format != "markdown":
        raise typer.BadParameter("Expected markdown")
    try:
        typer.echo(
            comparison(
                json.loads(baseline.read_text()), json.loads(candidate.read_text())
            )
        )
    except (OSError, ValueError, KeyError) as exc:
        raise typer.BadParameter(str(exc)) from exc


@app.command("trace")
def show_trace(path: Path, case: str | None = None) -> None:
    """Print matching trials as formatted JSON."""
    for row in trace.read(path, case):
        typer.echo(json.dumps(row, indent=2))
