from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from buy_or_wait.groq_client import GroqError, GroqGateway, QuotaLimiter, strict_schema


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def sleep(self, duration: float) -> None:
        self.now += duration


def gateway(monkeypatch: pytest.MonkeyPatch, handler: Any, **kwargs: Any) -> GroqGateway:
    monkeypatch.setenv("GROQ_API_KEY", "synthetic-test-credential")
    clock = Clock()
    return GroqGateway(client=httpx.Client(transport=httpx.MockTransport(handler)), clock=clock, sleep=clock.sleep, **kwargs)


def response(value: Any = None) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(value or {"ok": True})}}],
                                     "usage": {"prompt_tokens": 40, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 10}}})


def call(client: GroqGateway) -> dict[str, Any]:
    return client.complete(model="openai/gpt-oss-20b", system="Return JSON.", content="test", schema={"type": "object", "properties": {"ok": {"type": "boolean"}}}, stage="test", max_tokens=20)


def test_missing_key_fails_without_network(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(GroqError, match="not configured"):
        GroqGateway()


def test_actual_usage_includes_cached_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    client = gateway(monkeypatch, lambda request: response())
    assert call(client) == {"ok": True}
    record = client.usage[0]
    assert record.input_tokens == 40 and record.output_tokens == 12 and record.cached_tokens == 10
    assert record.success and record.usage_available and record.estimated_cost_usd > 0


def test_retry_counts_each_attempt_without_fabricated_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal counter
        counter += 1
        return httpx.Response(429, headers={"retry-after": "2"}) if counter == 1 else response()

    client = gateway(monkeypatch, handler)
    assert call(client)["ok"]
    assert len(client.usage) == 2 and client.usage[0].attempt == 1 and client.usage[1].attempt == 2
    assert not client.usage[0].usage_available and client.usage[0].total_tokens == 0
    assert client.usage[0].logical_call_id == client.usage[1].logical_call_id


def test_permanent_error_is_not_retried_or_echoed(monkeypatch: pytest.MonkeyPatch) -> None:
    client = gateway(monkeypatch, lambda request: httpx.Response(401, json={"error": "secret response details"}))
    with pytest.raises(GroqError) as failure:
        call(client)
    assert len(client.usage) == 1 and "secret response details" not in str(failure.value)


def test_timeout_retries_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("untrusted response", request=request)

    client = gateway(monkeypatch, handler)
    with pytest.raises(GroqError):
        call(client)
    assert len(client.usage) == 3


def test_experiment_budget_is_real_call_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    client = gateway(monkeypatch, lambda request: response(), experimental=True, experimental_call_budget=1)
    call(client)
    with pytest.raises(GroqError, match="experimental"):
        call(client)
    assert len(client.usage) == 1


def test_limiter_honors_observed_headers() -> None:
    clock = Clock()
    limiter = QuotaLimiter(clock, clock.sleep)
    limiter.observe("model", httpx.Headers({"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "1m2s"}))
    assert limiter.acquire("model", 5) >= 62000


def test_schema_is_strict_recursively_without_mutating_input() -> None:
    original = {"type": "object", "properties": {"optional": {"type": ["string", "null"], "default": None}}}
    result = strict_schema(original)
    assert result["required"] == ["optional"] and result["additionalProperties"] is False
    assert "default" not in result["properties"]["optional"]
    assert "required" not in original


def test_json_compatibility_model_gets_schema_prompt(monkeypatch: pytest.MonkeyPatch) -> None:
    payload: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        payload.update(json.loads(request.content))
        return response()

    client = gateway(monkeypatch, handler)
    client.complete(model="qwen/qwen3.6-27b", system="JSON", content="test", schema={"type": "object", "properties": {}}, stage="test", max_tokens=20)
    assert payload["response_format"]["type"] == "json_object"
    assert "Required JSON schema:" in payload["messages"][0]["content"]


def test_capacity_routes_to_verified_escalation_model(monkeypatch: pytest.MonkeyPatch) -> None:
    client = gateway(monkeypatch, lambda request: response())
    primary, escalation = "openai/gpt-oss-20b", "openai/gpt-oss-120b"
    client.limiter.acquire(primary, 7000)
    assert client.route_models([primary, escalation], "message_extraction") == [escalation, primary]
    assert client.route_models([primary, escalation], "message_extraction", {primary})[0] == primary


def test_single_call_larger_than_token_window_fails_without_request(monkeypatch: pytest.MonkeyPatch) -> None:
    client = gateway(monkeypatch, lambda request: response())
    with pytest.raises(GroqError, match="split"):
        client.complete(model="openai/gpt-oss-20b", system="JSON", content="a" * 40000,
                        schema={"type": "object", "properties": {}}, stage="test")
    assert client.usage == []


def test_error_code_metadata_retains_no_provider_body(monkeypatch: pytest.MonkeyPatch) -> None:
    client = gateway(monkeypatch, lambda request: httpx.Response(400, json={"error": {"code": "json_validate_failed", "failed_generation": "private source text"}}))
    with pytest.raises(GroqError):
        call(client)
    assert client.usage[0].error_code == "json_validate_failed"
    assert "private source text" not in client.usage[0].model_dump_json()


def test_length_finish_reason_is_rejected_even_with_valid_json(monkeypatch: pytest.MonkeyPatch) -> None:
    client = gateway(monkeypatch, lambda request: httpx.Response(200, json={"choices": [{"finish_reason": "length", "message": {"content": '{"ok":true}'}}], "usage": {"prompt_tokens": 20, "completion_tokens": 20}}))
    with pytest.raises(GroqError):
        call(client)
    assert len(client.usage) == 1
    assert client.usage[0].finish_reason == "length" and not client.usage[0].success
    assert client.usage[0].max_completion_tokens == 20 and client.usage[0].usage_available


def test_quota_wait_cannot_cross_run_deadline() -> None:
    clock = Clock()
    limiter = QuotaLimiter(clock, clock.sleep)
    limiter.observe("model", httpx.Headers({"x-ratelimit-remaining-tokens": "0", "x-ratelimit-reset-tokens": "60s"}))
    with pytest.raises(GroqError, match="wall-time"):
        limiter.acquire("model", 5, deadline=20)
    assert clock.now == 0
    assert limiter.daily_calls == {}


def test_http_timeout_is_bounded_by_remaining_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    observed: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed.append(request.extensions["timeout"]["read"])
        return response()

    client = gateway(monkeypatch, handler, max_wall_seconds=7)
    call(client)
    assert observed == [7]


def test_oversized_vision_retry_reduces_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        sizes.append(sum(item["type"] == "image_url" for item in body["messages"][1]["content"]))
        return httpx.Response(413, json={"error": {"code": "rate_limit_exceeded"}}) if len(sizes) == 1 else response()

    client = gateway(monkeypatch, handler)
    client.complete(model="qwen/qwen3.6-27b", system="JSON", content=[{"type": "text", "text": "Read image"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,synthetic"}},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,synthetic"}}],
                    schema={"type": "object", "properties": {}}, stage="vision_escalation", image_count=2, max_tokens=2048)
    assert sizes == [2, 1]
    assert len(client.usage) == 2 and client.usage[0].status_code == 413 and client.usage[1].success
