import json
from collections.abc import Iterator
from pathlib import Path


def snapshot(row: dict) -> dict:
    """Freeze trial data and keep malformed adapter results local to one trial."""
    try:
        return json.loads(json.dumps(row, allow_nan=False))
    except (ValueError, TypeError, OverflowError) as exc:
        row["passed"] = False
        row["error"] = row.get("error") or f"Invalid trace data: {exc}"
        for key, value in row.items():
            try:
                json.dumps(value, allow_nan=False)
            except (ValueError, TypeError, OverflowError):
                row[key] = None if key != "events" else []
        return row


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def read(path: Path, case: str | None = None) -> Iterator[dict]:
    with path.open(encoding="utf8") as stream:
        for line in stream:
            row = json.loads(line)
            if case is None or row["case_id"] == case:
                yield row
