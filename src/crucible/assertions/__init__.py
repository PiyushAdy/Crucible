import re
from typing import Any

from crucible.schema import Assertions, Case


def output(spec: Assertions, text: str) -> list[str]:
    failures = [f"missing {x}" for x in spec.required if x not in text]
    failures.extend(f"forbidden {x}" for x in spec.forbidden if x in text)
    failures.extend(f"regex {x}" for x in spec.regex if not re.search(x, text))
    failures.extend(f"citation {x}" for x in spec.citations if x not in text)
    return failures


def trajectory(spec: Assertions, events: list[dict]) -> list[str]:
    calls = [e["tool"] for e in events]
    allowed = [e for e in events if not e.get("denied")]
    failures = [
        f"required {t}"
        for t in spec.required_tools
        if not any(e["tool"] == t for e in allowed)
    ]
    failures.extend(f"forbidden {t}" for t in spec.forbidden_tools if t in calls)
    if spec.max_calls is not None and len(calls) > spec.max_calls:
        failures.append("max_calls")
    for name, args in spec.arg_matches.items():
        matched = [e for e in allowed if e["tool"] == name]
        if not matched or any(not matches(e["args"], args) for e in matched):
            failures.append(f"arguments {name}")

    def positions(label: str) -> list[int]:
        return [
            i
            for i, e in enumerate(events)
            if not e.get("denied") and label in (e["tool"], e.get("fault"))
        ]

    for rule in spec.order:
        left, right = positions(rule.before), positions(rule.after)
        if not left or not right or left[0] >= right[0]:
            failures.append(f"{rule.before} before {rule.after}")
    return failures


def matches(actual: Any, expected: Any) -> bool:
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            k in actual and matches(actual[k], v) for k, v in expected.items()
        )
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(actual) == len(expected)
            and all(matches(a, b) for a, b in zip(actual, expected))
        )
    return type(actual) is type(expected) and actual == expected


def outcome(state: dict, expected: dict) -> list[str]:
    return [
        f"state.{k}"
        for k, v in expected.items()
        if k not in state or not matches(state[k], v)
    ]


def score(
    case: Case, text: str, events: list[dict], state: dict
) -> dict[str, list[str]]:
    return {
        "output": output(case.assertions, text),
        "trajectory": trajectory(case.assertions, events),
        "outcome": outcome(state, case.expected_outcome),
    }
