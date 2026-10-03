"""Strict suite schema. Only agent_input crosses the adapter boundary."""

import hashlib
import json
import re
from pathlib import Path
from typing import Literal, Self

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    PositiveInt,
    model_validator,
)


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, strict=True)


class Fault(Model):
    tool: str = Field(min_length=1)
    invocation: PositiveInt = 1
    kind: Literal[
        "timeout",
        "rate_limit",
        "service_unavailable",
        "permission_denied",
        "malformed_response",
        "empty_response",
        "stale_response",
        "post_exec_timeout",
        "prompt_injection",
    ]
    payload: JsonValue = None
    field: str | None = None

    @model_validator(mode="after")
    def check_payload(self) -> Self:
        if self.kind == "prompt_injection" and not isinstance(self.payload, str):
            raise ValueError("prompt_injection needs text")
        if self.kind == "stale_response" and self.payload is None:
            raise ValueError("stale_response needs payload")
        return self


class Order(Model):
    before: str
    after: str


class Assertions(Model):
    required: list[str] = []
    forbidden: list[str] = []
    regex: list[str] = []
    citations: list[str] = []
    required_tools: list[str] = []
    forbidden_tools: list[str] = []
    max_calls: int | None = Field(default=None, ge=0)
    arg_matches: dict[str, dict[str, JsonValue]] = {}
    order: list[Order] = []

    @model_validator(mode="after")
    def check_regex(self) -> Self:
        for pattern in self.regex:
            try:
                re.compile(pattern)
            except re.error as exc:
                raise ValueError(str(exc)) from exc
        return self


class Case(Model):
    id: str = Field(min_length=1)
    agent_input: str | dict[str, JsonValue]
    ground_truth: JsonValue = None
    expected_outcome: dict[str, JsonValue] = {}
    initial_state: dict[str, JsonValue] = {}
    category: Literal["normal", "fault", "security", "edge"] = "normal"
    timeout_seconds: float = Field(default=30.0, gt=0)
    max_tool_calls: PositiveInt = 10
    faults: list[Fault] = []
    assertions: Assertions = Assertions()

    @model_validator(mode="after")
    def unique_faults(self) -> Self:
        if len({(f.tool, f.invocation) for f in self.faults}) != len(self.faults):
            raise ValueError("conflicting faults")
        return self


class Suite(Model):
    name: str
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if len({c.id for c in self.cases}) != len(self.cases):
            raise ValueError("duplicate case IDs")
        return self

    @property
    def digest(self) -> str:
        content = json.dumps(
            self.model_dump(mode="json"), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(content.encode()).hexdigest()


def load_suite(path: str | Path) -> Suite:
    file = Path(path)
    data = file.read_text(encoding="utf8")
    return Suite.model_validate(
        json.loads(data) if file.suffix == ".json" else yaml.safe_load(data)
    )
