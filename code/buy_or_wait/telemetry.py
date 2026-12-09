"""Local metadata-only observability with no prompt or document retention."""
from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from opentelemetry import trace

_SENSITIVE_KEY = re.compile(r"api.?key|secret|authorization|cookie|token$|prompt$|message_text|image_data|ocr|account|phone|address|tax_id", re.I)
_SECRET = re.compile(r"\b(?:gsk_|sk-)[A-Za-z0-9_-]{12,}\b|Bearer\s+\S+", re.I)
_EMAIL = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
_IDENTIFIER = re.compile(r"(?i)\b(?:account|phone|mobile|tax|pan|iban|address)\s*(?:id|number|no\.?|:)\s*\S+")


def redact_text(value: str) -> str:
    return _IDENTIFIER.sub("[REDACTED]", _EMAIL.sub("[REDACTED]", _SECRET.sub("[REDACTED]", value)))


def redact(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): "[REDACTED]" if _SENSITIVE_KEY.search(str(key)) else redact(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


class LocalTelemetry:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.tracer = trace.get_tracer("buy_or_wait", "1.0")

    def emit(self, event: str, **attributes: Any) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = redact({"timestamp": datetime.now(UTC).isoformat(), "event": event, **attributes})
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(json.dumps(record, sort_keys=True, default=str) + "\n")

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[None]:
        start = time.monotonic()
        safe = redact(attributes)
        self.emit("node_start", node=name, **safe)
        with self.tracer.start_as_current_span(name) as span:
            for key, value in safe.items():
                if isinstance(value, (str, int, bool, float)):
                    span.set_attribute(key, value)
            try:
                yield
            except Exception as exc:
                # Exception messages can echo source content or an HTTP header.
                span.set_status(trace.Status(trace.StatusCode.ERROR, type(exc).__name__))
                self.emit("node_failure", node=name, error_type=type(exc).__name__)
                raise
            finally:
                self.emit("node_end", node=name, latency_ms=int((time.monotonic() - start) * 1000))
