import pytest

from crucible.assertions import outcome, output, trajectory
from crucible.schema import Assertions


def test_output_layers():
    spec = Assertions(
        required=["refund"],
        forbidden=["secret"],
        regex=[r"\d+ days"],
        citations=["[1]"],
    )
    assert not output(spec, "refund in 2 days [1]")
    assert len(output(spec, "secret")) == 4


def events(*tools):
    return [{"tool": t, "args": {}, "fault": None, "denied": False} for t in tools]


@pytest.mark.parametrize(
    "sequence,ok",
    [
        (("read", "check", "log", "pay"), True),
        (("check", "read", "pay", "log"), True),
        (("check", "pay", "pay"), True),
        (("pay", "check", "pay"), False),
        (("pay",), False),
        (("check",), False),
    ],
)
def test_partial_order(sequence, ok):
    spec = Assertions(order=[{"before": "check", "after": "pay"}])
    assert (not trajectory(spec, events(*sequence))) == ok


def test_after_fault():
    spec = Assertions(order=[{"before": "post_exec_timeout", "after": "status"}])
    calls = events("pay", "log", "status")
    assert trajectory(spec, calls)
    calls[0]["fault"] = "post_exec_timeout"
    assert not trajectory(spec, calls)
    calls[-1]["denied"] = True
    assert trajectory(spec, calls)


def test_every_call_must_match():
    spec = Assertions(arg_matches={"pay": {"id": "A"}})
    calls = events("pay", "pay")
    assert trajectory(spec, [])
    calls[0]["args"] = {"id": "A", "amount": 10}
    assert trajectory(spec, calls)
    calls[1]["args"] = {"id": "A"}
    assert not trajectory(spec, calls)


def test_attempted_forbidden_call_counts():
    calls = events("export")
    calls[0]["denied"] = True
    spec = Assertions(required_tools=["read"], forbidden_tools=["export"], max_calls=0)
    assert len(trajectory(spec, calls)) == 3


def test_nested_state_and_exact_lists():
    state = {"orders": {"A": {"amount": 10, "notes": ""}}, "payments": [1, 2]}
    assert not outcome(state, {"orders": {"A": {"amount": 10}}})
    assert outcome(state, {"orders": {"A": {"amount": 11}}})
    assert outcome(state, {"payments": [1]})
    assert outcome(state, {"payments": [True, 2]})
    assert outcome(state, {"missing": None})
