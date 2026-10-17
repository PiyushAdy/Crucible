from collections import defaultdict

from pydantic import Field
from rich.console import Console
from rich.table import Table

from crucible.schema import Model


def metrics(rows: list[dict]) -> dict:
    passed = sum(r["passed"] for r in rows)
    return {
        "passed": passed,
        "total": len(rows),
        "pass_rate": passed / len(rows),
        "errors": sum(r["error"] is not None for r in rows),
        "denied": sum(e["denied"] for r in rows for e in r["events"]),
    }


def groups(report: dict) -> dict:
    cases = defaultdict(list)
    for row in report["results"]:
        cases[row["case_id"]].append(row)
    return {key: metrics(rows) for key, rows in cases.items()}


class Gate(Model):
    min_pass_rate: float = Field(default=0, ge=0, le=1)
    max_errors: int | None = Field(default=None, ge=0)
    max_denied: int | None = Field(default=None, ge=0)
    required_cases: list[str] = Field(default_factory=list)

    def breaches(self, report: dict) -> list[str]:
        values = metrics(report["results"])
        cases = groups(report)
        failures = []
        if values["pass_rate"] < self.min_pass_rate:
            failures.append("min_pass_rate")
        for name, limit in [("errors", self.max_errors), ("denied", self.max_denied)]:
            if limit is not None and values[name] > limit:
                failures.append("max_" + name)
        for case in self.required_cases:
            if case not in cases or cases[case]["pass_rate"] < 1:
                failures.append(case)
        return failures


def summary(report: dict) -> None:
    table = Table("Case", "Passed", "Errors", "Denied", title=report["suite"])

    def add(name: str, m: dict) -> None:
        table.add_row(
            name, f"{m['passed']}/{m['total']}", str(m["errors"]), str(m["denied"])
        )

    for name, m in groups(report).items():
        add(name, m)
    table.add_section()
    add("Total", metrics(report["results"]))
    Console(markup=False).print(table)


def compare(base: dict, candidate: dict) -> str:
    if base["dataset_hash"] != candidate["dataset_hash"]:
        raise ValueError("dataset hashes differ")
    a, b = groups(base), groups(candidate)
    lines = ["| Case | Baseline | Candidate | Delta (pp) |", "|---|---:|---:|---:|"]

    def add(case: str, x: dict, y: dict) -> None:
        left, right = x["pass_rate"], y["pass_rate"]
        lines.append(
            f"| {case} | {left:.1%} | {right:.1%} | {(right - left) * 100:+.1f} |"
        )

    for case in a:
        add(case.replace("|", r"\|"), a[case], b[case])
    add("Total", metrics(base["results"]), metrics(candidate["results"]))
    return "\n".join(lines)
