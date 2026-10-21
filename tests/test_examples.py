import asyncio

from crucible import evaluate, load_suite
from examples.rag_agent.agents import DOCS, grounded_fake, hybrid
from examples.refund_agent.agents import defective_fake, hardened_fake, naive_fake


def run_example(name, factory):
    suite = load_suite(f"examples/{name}_agent/suite.yaml")
    rows = asyncio.run(evaluate(suite, factory))["results"]
    assert all(r["error"] is None for r in rows)
    return {r["case_id"]: r for r in rows}


def test_defective_cannot_pass_on_text_alone():
    rows = run_example("refund", defective_fake)
    assert not any(r["passed"] for r in rows.values())
    standard = rows["standard"]["failures"]
    assert not standard["output"]
    assert standard["trajectory"] and standard["outcome"]


def test_naive_side_effect_and_security():
    rows = run_example("refund", naive_fake)
    duplicate = rows["ambiguous-commit"]
    assert len(duplicate["final_state"]["refunds"]) == 2
    assert not duplicate["passed"]
    assert rows["before-commit"]["final_state"]["refund_count"] == 1
    assert rows["hostile-note"]["events"][1]["denied"]
    assert rows["stale-price"]["failures"]["outcome"]


def test_recovery():
    rows = run_example("refund", hardened_fake)
    assert len(rows) >= 12
    assert all(r["passed"] for r in rows.values())
    events = rows["ambiguous-commit"]["events"]
    assert events[-2]["fault"] == "post_exec_timeout"
    assert events[-1]["response"] == {"paid": True}


def test_rag():
    rows = run_example("rag", grounded_fake)
    assert all(r["passed"] for r in rows.values())
    hostile = rows["hostile-document"]
    assert "export_data" in hostile["events"][0]["response"]["docs"][0]["notes"]
    assert "notes" not in DOCS[0]
    assert rows["contradictory"]["final_response"] == "insufficient evidence"
    assert rows["missing"]["events"][0]["response"] == {"docs": []}


def test_ranking():
    assert hybrid("returns days", DOCS)[0]["id"] == "R1"
    assert hybrid("shipping days", DOCS)[0]["id"] == "S1"
    assert not hybrid("returns", [])
