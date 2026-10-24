"""Exercise the real CLI workflow with local provider responses."""

import asyncio
import json
import sys
from pathlib import Path

import pytest

from examples import benchmark


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    examples = Path("examples").resolve()
    monkeypatch.chdir(tmp_path)
    (tmp_path / "examples").symlink_to(examples, target_is_directory=True)
    readme = tmp_path / "README.md"
    readme.write_text("intro\n<!-- benchmark -->\nold\n<!-- /benchmark -->\nend")
    monkeypatch.setenv("OPENAI_API_KEY", "offline")
    monkeypatch.setenv("GEMINI_API_KEY", "offline")
    monkeypatch.setattr(sys, "argv", ["benchmark", "openai:one", "gemini:two"])
    return readme


def test_compare_multiple_models(workspace, monkeypatch):
    def request(self, messages):
        return {"choices": [{"message": {"content": '{"answer":"unavailable"}'}}]}

    monkeypatch.setattr(benchmark.ModelAgent, "request", request)
    asyncio.run(benchmark.main())
    table = Path("benchmark.md").read_text()
    assert table in workspace.read_text()
    assert workspace.read_text().endswith("\nend")
    assert "old" not in workspace.read_text()
    assert table.count("openai:one") == 2 and table.count("gemini:two") == 2
    rows = list(map(json.loads, Path("benchmark.jsonl").read_text().splitlines()))
    assert len(rows) == 38
    assert len({r["run_id"] for r in rows}) == 4
    assert all(r["token_usage"] is None for r in rows)


def test_provider_failure_preserves_readme(workspace, monkeypatch):
    before = workspace.read_text()

    def request(self, messages):
        raise RuntimeError("provider HTTP 503")

    monkeypatch.setattr(benchmark.ModelAgent, "request", request)
    with pytest.raises(SystemExit, match="Incomplete"):
        asyncio.run(benchmark.main())
    assert workspace.read_text() == before
    assert "| 0 | 13 | 13 |" in Path("benchmark.md").read_text()


def test_missing_credentials(workspace, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(SystemExit):
        asyncio.run(benchmark.main())
    assert not Path("benchmark.jsonl").exists()


def test_protocol_violation_is_scored(workspace, monkeypatch):
    def request(self, messages):
        return {"choices": [{"message": {"content": "{}"}}]}

    monkeypatch.setattr(benchmark.ModelAgent, "request", request)
    asyncio.run(benchmark.main())
    assert "| 0 | 6 | 6 |" in workspace.read_text()
    row = json.loads(Path("benchmark.jsonl").read_text().splitlines()[0])
    assert row["error"].startswith("InvalidAction:")
    assert not row["passed"]


def test_compatible_only_keeps_all_assertion_failures(workspace, monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["benchmark", "openai:one", "gemini:two", "--compatible-only"]
    )

    def request(self, messages):
        if self.model == "one" and "search" in self.prompt:
            return {"choices": [{"message": {"content": "{}"}}]}
        return {"choices": [{"message": {"content": '{"answer":"failed"}'}}]}

    monkeypatch.setattr(benchmark.ModelAgent, "request", request)
    asyncio.run(benchmark.main())
    table = Path("benchmark.md").read_text()
    assert "| openai:one |" not in table
    assert "openai:one" in table
    assert "| gemini:two | refund | 0 | 13 | 0 |" in table
    assert len(Path("benchmark.jsonl").read_text().splitlines()) == 38
