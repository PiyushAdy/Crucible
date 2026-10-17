import json

import pytest
from typer.testing import CliRunner

from crucible.cli import app
from crucible.reporting import Gate

runner = CliRunner()
suite = "examples/refund_agent/suite.yaml"


def invoke(tmp_path, name, gate=None):
    args = [
        "run",
        suite,
        "--agent",
        "examples.refund_agent.agents:" + name + "_fake",
        "--out",
        str(tmp_path / f"{name}.json"),
        "--trials",
        "2",
        "--concurrency",
        "2",
    ]
    if gate:
        policy = tmp_path / "gate.yaml"
        policy.write_text(gate)
        args.extend(["--gate", str(policy)])
    return runner.invoke(app, args)


def test_pass_and_fail_gate(tmp_path):
    gate = "min_pass_rate: 1.0\nmax_errors: 0\nrequired_cases: [ambiguous-commit]"
    failed = invoke(tmp_path, "naive", gate)
    assert failed.exit_code == 1 and "Gate failed" in failed.output
    passed = invoke(tmp_path, "hardened", gate)
    assert passed.exit_code == 0, passed.output
    assert (
        json.loads((tmp_path / "hardened.json").read_text())["summary"]["passed"] == 26
    )


def test_compare_and_trace(tmp_path):
    for name in ["naive", "hardened"]:
        assert invoke(tmp_path, name).exit_code == 0
    result = runner.invoke(
        app,
        [
            "compare",
            str(tmp_path / "naive.json"),
            str(tmp_path / "hardened.json"),
            "--format",
            "markdown",
        ],
    )
    assert result.exit_code == 0
    assert "| ambiguous-commit | 0.0% | 100.0% | +100.0 |" in result.output
    result = runner.invoke(
        app, ["trace", str(tmp_path / "naive.jsonl"), "--case", "ambiguous-commit"]
    )
    assert result.exit_code == 0
    assert result.output.count('"case_id"') == 2
    assert "post_exec_timeout" in result.output


def test_validate_and_bad_config(tmp_path):
    assert runner.invoke(app, ["validate", suite]).exit_code == 0
    broken = tmp_path / "bad.yaml"
    broken.write_text("cases: []")
    assert runner.invoke(app, ["validate", str(broken)]).exit_code == 2
    assert invoke(tmp_path, "missing").exit_code == 2
    assert invoke(tmp_path, "naive", "min_pass_rate: 90").exit_code == 2


@pytest.mark.parametrize(
    "policy,expected",
    [
        ({"max_denied": 0}, ["max_denied"]),
        ({"max_errors": 0}, ["max_errors"]),
        ({"required_cases": ["missing"]}, ["missing"]),
        ({"min_pass_rate": 0.5}, []),
    ],
)
def test_gate_boundaries(policy, expected):
    report = {
        "results": [
            {"case_id": "a", "passed": True, "error": None, "events": []},
            {
                "case_id": "a",
                "passed": False,
                "error": "timeout",
                "events": [{"denied": True}],
            },
        ]
    }
    assert Gate(**policy).breaches(report) == expected


def test_report_cannot_overwrite_suite(tmp_path):
    source = tmp_path / "suite.yaml"
    original = "name: demo\ncases: [{id: demo, agent_input: hello}]"
    source.write_text(original)
    result = runner.invoke(
        app,
        [
            "run",
            str(source),
            "--agent",
            "examples.refund_agent.agents:naive_fake",
            "--out",
            str(source),
        ],
    )
    assert result.exit_code == 2
    assert source.read_text() == original


def test_different_hashes_cannot_be_compared(tmp_path):
    base = tmp_path / "base.json"
    candidate = tmp_path / "candidate.json"
    base.write_text('{"dataset_hash":"abc"}')
    candidate.write_text('{"dataset_hash":"def"}')
    result = runner.invoke(app, ["compare", str(base), str(candidate)])
    assert result.exit_code == 2
    assert "hashes differ" in result.output
