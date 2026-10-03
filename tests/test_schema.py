import json
from hashlib import sha256

import pytest
from pydantic import ValidationError

from crucible.schema import Case, Suite, load_suite


def test_canonical_digest(tmp_path):
    yaml_file = tmp_path / "demo.yaml"
    yaml_file.write_text("name: demo\ncases: [{id: one, agent_input: hello}]")
    json_file = tmp_path / "demo.json"
    json_file.write_text('{"cases":[{"agent_input":"hello","id":"one"}],"name":"demo"}')
    suite = load_suite(yaml_file)
    canonical = json.dumps(suite.model_dump(), sort_keys=True, separators=(",", ":"))
    assert suite.digest == sha256(canonical.encode()).hexdigest()
    assert suite.digest == load_suite(json_file).digest
    suite.cases[0].ground_truth = "secret"
    assert suite.digest != load_suite(json_file).digest


@pytest.mark.parametrize(
    "field,value",
    [
        ("category", "unknown"),
        ("timeout_seconds", 0),
        ("timeout_seconds", float("inf")),
        ("max_tool_calls", False),
        ("max_tool_calls", -1),
        ("agent_input", None),
        ("assertions", {"regex": ["("]}),
        ("assertions", {"misspelled": []}),
        ("faults", [{"tool": "read", "kind": "timeout", "invocation": 0}]),
        ("faults", [{"tool": "read", "kind": "unknown"}]),
        ("faults", [{"tool": "read", "kind": "stale_response"}]),
        ("faults", [{"tool": "read", "kind": "prompt_injection", "payload": 12}]),
        ("faults", [{"tool": "read", "kind": "timeout"}] * 2),
    ],
)
def test_invalid_case(field, value):
    with pytest.raises(ValidationError):
        Case.model_validate({"id": "a", "agent_input": "hello", field: value})


def test_duplicate_ids():
    case = Case(id="a", agent_input="hello")
    with pytest.raises(ValidationError, match="duplicate"):
        Suite(name="demo", cases=[case, case])


def test_yaml_safe_load(tmp_path):
    path = tmp_path / "suite.yaml"
    path.write_text("!!python/tuple [1,2]")
    import yaml

    with pytest.raises(yaml.constructor.ConstructorError):
        load_suite(path)
