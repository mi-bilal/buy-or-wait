"""Recording OpenTelemetry spans exported exclusively to redacted local JSONL."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult

from .telemetry import LocalTelemetry


class _LocalSpanExporter(SpanExporter):
    def __init__(self, telemetry: LocalTelemetry) -> None:
        self.telemetry = telemetry

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            context = span.context
            self.telemetry.emit(
                "otel_span", name=span.name,
                trace_id=format(context.trace_id, "032x") if context else "",
                span_id=format(context.span_id, "016x") if context else "",
                start_time_ns=span.start_time, end_time_ns=span.end_time,
                status=span.status.status_code.name, attributes=dict(span.attributes or {}),
            )
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        return None


class RecordingTelemetry(LocalTelemetry):
    """Each run owns a provider; no global or hosted exporter is installed."""

    def __init__(self, path: Path | None = None) -> None:
        super().__init__(path)
        self.provider = TracerProvider(resource=Resource.create({"service.name": "buy-or-wait"}), shutdown_on_exit=False)
        self.provider.add_span_processor(SimpleSpanProcessor(_LocalSpanExporter(self)))
        self.tracer = self.provider.get_tracer("buy_or_wait", "1.0.0")

    def close(self) -> None:
        self.provider.shutdown()
