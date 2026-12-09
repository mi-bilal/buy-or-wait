from __future__ import annotations

import json
from pathlib import Path

import pytest

from buy_or_wait.observability import RecordingTelemetry


def test_real_otel_span_is_recorded_and_redacted(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    telemetry = RecordingTelemetry(path)
    with telemetry.span("synthetic_stage", api_key="sensitive synthetic fixture", request_count=2):
        pass
    telemetry.close()
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    span = next(record for record in records if record["event"] == "otel_span")
    assert span["trace_id"] != "0" * 32
    assert span["attributes"]["api_key"] == "[REDACTED]"
    assert span["attributes"]["request_count"] == 2
    assert "sensitive synthetic fixture" not in path.read_text(encoding="utf-8")


def test_exception_message_does_not_leak_to_traces(tmp_path: Path) -> None:
    path = tmp_path / "trace.jsonl"
    telemetry = RecordingTelemetry(path)
    with pytest.raises(RuntimeError), telemetry.span("failing_stage"):
        raise RuntimeError("private arbitrary data")
    telemetry.close()
    records = path.read_text(encoding="utf-8")
    assert "private arbitrary data" not in records
    assert '"status": "ERROR"' in records
