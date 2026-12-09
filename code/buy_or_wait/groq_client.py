"""Groq-only transport with bounded retries, quota control and exact usage lineage."""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import random
import re
import time
import uuid
from collections import deque
from collections.abc import Callable
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import httpx
from PIL import Image

from .evidence_types import UsageRecord
from .telemetry import LocalTelemetry

API_URL = "https://api.groq.com/openai/v1"
TEXT_MODELS = ("openai/gpt-oss-20b", "openai/gpt-oss-120b")
VISION_MODELS = ("qwen/qwen3.8-27b", "qwen/qwen3.6-27b")
STRICT_MODELS = frozenset((*TEXT_MODELS, VISION_MODELS[0]))
PRICING_DATE = date(2026, 9, 13)
PRICES: dict[str, tuple[Decimal, Decimal]] = {
    TEXT_MODELS[0]: (Decimal("0.075"), Decimal("0.30")),
    TEXT_MODELS[1]: (Decimal("0.15"), Decimal("0.60")),
    VISION_MODELS[0]: (Decimal("0.80"), Decimal("4.00")),
    VISION_MODELS[1]: (Decimal("0.60"), Decimal("3.00")),
}


class GroqError(RuntimeError):
    """Redacted provider failure; never contains a response body or credential."""


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Groq strict schemas require every property and no additional properties."""
    copied = json.loads(json.dumps(schema))

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("default", None)
            if node.get("type") == "object":
                node["additionalProperties"] = False
                node["required"] = list(node.get("properties", {}))
            for value in node.values():
                visit(value)
        elif isinstance(node, list):
            for value in node:
                visit(value)

    visit(copied)
    return cast(dict[str, Any], copied)


def _duration_seconds(value: str) -> float:
    try:
        return max(0.0, float(value))
    except ValueError:
        units = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
        return sum(float(number) * units[unit] for number, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", value))


class QuotaLimiter:
    """Serial sliding-minute budget; provider remaining/reset headers take priority."""
    def __init__(self, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep) -> None:
        self.clock, self.sleep = clock, sleep
        self.windows: dict[str, deque[tuple[float, int]]] = {}
        self.daily_tokens: dict[str, int] = {}
        self.daily_calls: dict[str, int] = {}
        self.blocked_until: dict[str, float] = {}
        self.tpm: dict[str, int] = {}
        self.remaining_day_calls: dict[str, int] = {}

    def acquire(self, model: str, estimated_tokens: int, experimental: bool = False, *, deadline: float | None = None) -> int:
        if self.daily_calls.get(model, 0) >= (200 if experimental else 1000):
            raise GroqError("daily request reserve exhausted")
        if self.daily_tokens.get(model, 0) + estimated_tokens > (40000 if experimental else 200000):
            raise GroqError("daily token reserve exhausted")
        start = self.clock()
        window = self.windows.setdefault(model, deque())
        while True:
            now = self.clock()
            if deadline is not None and now >= deadline:
                raise GroqError("full-run wall-time budget exhausted before quota admission")
            while window and now - window[0][0] >= 60:
                window.popleft()
            wait = max(0.0, self.blocked_until.get(model, 0) - now)
            if window and (len(window) >= 30 or sum(tokens for _, tokens in window) + estimated_tokens > self.tpm.get(model, 8000)):
                wait = max(wait, 60 - (now - window[0][0]) + 0.05)
            if wait <= 0:
                break
            if deadline is not None and now + wait >= deadline:
                raise GroqError("quota wait exceeds the remaining full-run wall-time budget")
            self.sleep(min(wait, 60.0))
        window.append((self.clock(), estimated_tokens))
        self.daily_calls[model] = self.daily_calls.get(model, 0) + 1
        self.daily_tokens[model] = self.daily_tokens.get(model, 0) + estimated_tokens
        return int((self.clock() - start) * 1000)

    def wait_seconds(self, model: str, estimated_tokens: int) -> float:
        now = self.clock()
        active = [(timestamp, tokens) for timestamp, tokens in self.windows.get(model, ()) if now - timestamp < 60]
        wait = max(0.0, self.blocked_until.get(model, 0) - now)
        if active and (len(active) >= 30 or sum(tokens for _, tokens in active) + estimated_tokens > self.tpm.get(model, 8000)):
            wait = max(wait, 60 - (now - active[0][0]) + 0.05)
        return wait

    def observe(self, model: str, headers: httpx.Headers) -> None:
        limit = headers.get("x-ratelimit-limit-tokens")
        if limit and limit.isdigit():
            self.tpm[model] = int(limit)
        for kind in ("requests", "tokens"):
            remaining = headers.get(f"x-ratelimit-remaining-{kind}")
            reset = headers.get(f"x-ratelimit-reset-{kind}")
            if kind == "requests" and remaining and remaining.isdigit():
                self.remaining_day_calls[model] = int(remaining)
            if remaining == "0" and reset:
                self.blocked_until[model] = max(self.blocked_until.get(model, 0), self.clock() + _duration_seconds(reset))

    def reconcile(self, model: str, estimated_tokens: int, used_tokens: int) -> None:
        window = self.windows.get(model)
        if window:
            timestamp, _ = window.pop()
            window.append((timestamp, used_tokens))
        self.daily_tokens[model] = max(0, self.daily_tokens.get(model, 0) - estimated_tokens + used_tokens)


class GroqGateway:
    def __init__(self, *, client: httpx.Client | None = None, telemetry: LocalTelemetry | None = None,
                 max_wall_seconds: int = 2700, experimental: bool = False,
                 experimental_call_budget: int = 20,
                 usage_path: Path | None = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> None:
        key = os.environ.get("GROQ_API_KEY", "").strip()
        if not key:
            raise GroqError("GROQ_API_KEY is not configured in the environment")
        self.client = client or httpx.Client(base_url=API_URL, headers={"Authorization": f"Bearer {key}"}, timeout=120)
        self._owns_client = client is None
        self.telemetry = telemetry or LocalTelemetry()
        self.usage: list[UsageRecord] = []
        self.sleep, self.clock = sleep, clock
        self.limiter = QuotaLimiter(clock, sleep)
        self.deadline = clock() + max_wall_seconds
        self.experimental = experimental
        self.experimental_call_budget = experimental_call_budget
        self.capabilities: dict[str, Any] = {}
        self.observed_stage_tokens: dict[tuple[str, str], list[int]] = {}
        self.usage_path = usage_path if usage_path is not None else Path(".cache/groq-usage.jsonl") if self._owns_client else None
        if self.usage_path is not None and self.usage_path.exists():
            for line in self.usage_path.read_text(encoding="utf-8").splitlines():
                try:
                    prior = UsageRecord.model_validate_json(line)
                except ValueError:
                    continue
                if prior.timestamp.date() == datetime.now(UTC).date():
                    self.limiter.daily_calls[prior.model] = self.limiter.daily_calls.get(prior.model, 0) + 1
                    self.limiter.daily_tokens[prior.model] = self.limiter.daily_tokens.get(prior.model, 0) + prior.total_tokens

    def close(self) -> None:
        if self._owns_client:
            self.client.close()

    def _check_deadline(self) -> None:
        if self.clock() >= self.deadline:
            raise GroqError("full-run wall-time budget exhausted")

    def route_models(self, models: list[str], stage: str, cached_models: set[str] | None = None) -> list[str]:
        """Escalate to another verified model only when cache or capacity warrants it."""
        cached_models = cached_models or set()
        def priority(model: str) -> tuple[int, float, int]:
            observed = self.observed_stage_tokens.get((model, stage), [])
            estimate = max(observed[-3:]) * 105 // 100 if observed else 4500
            return (0 if model in cached_models else 1, self.limiter.wait_seconds(model, estimate), models.index(model))
        return sorted(models, key=priority)

    def probe(self, *, vision: bool = True) -> dict[str, Any]:
        self._check_deadline()
        try:
            response = self.client.get(API_URL + "/models", timeout=min(120.0, self.deadline - self.clock()))
            response.raise_for_status()
            available = {item["id"] for item in response.json().get("data", [])}
        except (httpx.HTTPError, ValueError, KeyError) as exc:
            raise GroqError("unable to list accessible Groq models") from exc
        text_models = [model for model in TEXT_MODELS if model in available]
        vision_models = [model for model in VISION_MODELS if model in available]
        schema = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"], "additionalProperties": False}
        working_text: list[str] = []
        for model in text_models:
            try:
                self.complete(model=model, system="Return JSON {\"ok\":true}.", content="Schema capability test.", schema=schema, stage="probe_text", max_tokens=512)
                working_text.append(model)
            except GroqError:
                continue
        working_vision: list[str] = []
        if vision:
            buffer = io.BytesIO()
            Image.new("RGB", (256, 256), "white").save(buffer, format="PNG")
            url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            for model in vision_models:
                try:
                    self.complete(model=model, system="Return JSON {\"ok\":true} when an image is present.",
                                  content=[{"type": "text", "text": "Is an image present?"}, {"type": "image_url", "image_url": {"url": url}}],
                                  schema=schema, stage="probe_vision", max_tokens=512, image_count=1)
                    working_vision.append(model)
                except GroqError:
                    continue
        if not working_text or (vision and not working_vision):
            raise GroqError("no accessible preferred model passed the required capability probe")
        self.capabilities = {"available_preferred": sorted(available & set((*TEXT_MODELS, *VISION_MODELS))),
                             "text_models": working_text, "vision_models": working_vision,
                             "strict_models": [model for model in (*working_text, *working_vision) if model in STRICT_MODELS],
                             "probed_at": datetime.now(UTC).isoformat()}
        return self.capabilities

    def complete(self, *, model: str, system: str, content: Any, schema: dict[str, Any], stage: str,
                 request_ids: tuple[str, ...] = (), max_tokens: int = 2048, image_count: int = 0) -> dict[str, Any]:
        schema = strict_schema(schema)
        prompt_hash, schema_hash = digest(system), digest(schema)
        logical_id = uuid.uuid4().hex
        # Do not estimate base64 bytes as language tokens.
        textual = content if isinstance(content, str) else " ".join(item.get("text", "") for item in content if isinstance(item, dict))
        input_estimate = (len(system) + len(textual) + len(json.dumps(schema))) // 4 + image_count * 2048
        # Single-call input alone must fit the known TPM window. Large batches
        # fail here so the caller can split them instead of sleeping forever.
        if input_estimate > self.limiter.tpm.get(model, 8000):
            raise GroqError("request input exceeds the current per-minute token limit; split the batch or image crops")
        observed = self.observed_stage_tokens.get((model, stage), [])
        estimated_tokens = max(observed[-3:]) * 105 // 100 if observed else input_estimate + min(max_tokens, 1600)
        estimated_tokens = min(estimated_tokens, self.limiter.tpm.get(model, 8000))
        payload: dict[str, Any] = {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
                                   "temperature": 0, "max_completion_tokens": max_tokens, "stream": False}
        payload["reasoning_effort"] = "low" if model in TEXT_MODELS else "none"
        if model in STRICT_MODELS:
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "financial_evidence", "strict": True, "schema": schema}}
        else:
            payload["response_format"] = {"type": "json_object"}
            payload["messages"][0]["content"] += "\nRequired JSON schema: " + json.dumps(schema)
        for attempt in range(1, 4):
            self._check_deadline()
            if self.experimental and len(self.usage) >= self.experimental_call_budget:
                raise GroqError("experimental inference call budget exhausted")
            wait_ms = self.limiter.acquire(model, estimated_tokens, self.experimental, deadline=self.deadline)
            self._check_deadline()
            start, response = self.clock(), None
            usage: dict[str, Any] = {}
            error: str | None = None
            error_code: str | None = None
            finish_reason: str | None = None
            result: dict[str, Any] | None = None
            retry_after = 0.0
            try:
                response = self.client.post(API_URL + "/chat/completions", json=payload, timeout=min(120.0, self.deadline - self.clock()))
                self.limiter.observe(model, response.headers)
                retry_after = _duration_seconds(response.headers.get("retry-after", "0"))
                if response.status_code >= 400:
                    error = f"http_{response.status_code}"
                    try:
                        provider_code = response.json().get("error", {}).get("code")
                        if isinstance(provider_code, str) and re.fullmatch(r"[A-Za-z0-9_-]{1,80}", provider_code):
                            error_code = provider_code
                    except (ValueError, AttributeError):
                        pass
                else:
                    data = response.json()
                    usage = data.get("usage") or {}
                    finish_reason = data["choices"][0].get("finish_reason")
                    text = data["choices"][0]["message"]["content"]
                    parsed = json.loads(text)
                    if finish_reason in ("length", "content_filter"):
                        error = "truncated_output" if finish_reason == "length" else "filtered_output"
                    elif not isinstance(parsed, dict):
                        error = "invalid_json_object"
                    else:
                        result = parsed
            except httpx.TimeoutException:
                error = "timeout"
            except httpx.HTTPError:
                error = "transport_error"
            except (ValueError, KeyError, TypeError, IndexError):
                error = "invalid_provider_response"
            input_tokens = int(usage.get("prompt_tokens", 0))
            output_tokens = int(usage.get("completion_tokens", 0))
            cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
            if usage:
                actual_tokens = max(0, input_tokens - cached) + output_tokens
                self.limiter.reconcile(model, estimated_tokens, actual_tokens)
                self.observed_stage_tokens.setdefault((model, stage), []).append(actual_tokens)
            price_in, price_out = PRICES.get(model, (Decimal(0), Decimal(0)))
            charged_input = Decimal(input_tokens - cached) + Decimal(cached) / 2 if model in TEXT_MODELS else Decimal(input_tokens)
            cost = (charged_input * price_in + Decimal(output_tokens) * price_out) / Decimal(1000000)
            record = UsageRecord(call_id=uuid.uuid4().hex, logical_call_id=logical_id, model=model, stage=stage,
                                 attempt=attempt, success=result is not None, input_tokens=input_tokens, output_tokens=output_tokens,
                                 cached_tokens=cached, usage_available=bool(usage), latency_ms=int((self.clock() - start) * 1000),
                                 rate_wait_ms=wait_ms, status_code=response.status_code if response is not None else None,
                                 error_type=error, error_code=error_code, request_ids=request_ids, prompt_hash=prompt_hash, schema_hash=schema_hash,
                                 timestamp=datetime.now(UTC), estimated_cost_usd=cost, experimental=self.experimental,
                                 finish_reason=finish_reason, max_completion_tokens=int(payload["max_completion_tokens"]))
            self.usage.append(record)
            if self.usage_path is not None:
                self.usage_path.parent.mkdir(parents=True, exist_ok=True)
                with self.usage_path.open("a", encoding="utf-8", newline="\n") as stream:
                    stream.write(record.model_dump_json() + "\n")
            self.telemetry.emit("model_call", **record.model_dump(mode="json"))
            if result is not None:
                if model in VISION_MODELS and stage.startswith("vision") and output_tokens >= 450:
                    delay = 61.0
                    if self.clock() + delay >= self.deadline:
                        raise GroqError("vision output quota wait exceeds the remaining full-run wall-time budget")
                    self.telemetry.emit("output_quota_wait", logical_call_id=logical_id, model=model, stage=stage, delay_ms=int(delay * 1000))
                    while delay > 0:
                        step = min(delay, 30.0)
                        self.sleep(step)
                        delay -= step
                return result
            if response is not None and response.status_code == 413 and image_count > 1 and attempt < 3:
                # Groq may reject a multimodal request against its token admission
                # limit before inference. Retry a smaller view set, never the same
                # oversized payload. The full image was examined in the first pass.
                image_items = [item for item in payload["messages"][1]["content"] if item.get("type") == "image_url"]
                text_items = [item for item in payload["messages"][1]["content"] if item.get("type") != "image_url"]
                image_items = image_items[-1:]
                payload["messages"][1]["content"] = [*text_items, *image_items]
                image_count = len(image_items)
                payload["max_completion_tokens"] = min(int(payload["max_completion_tokens"]), 2048)
                estimated_tokens = min(4500, self.limiter.tpm.get(model, 8000))
                self.telemetry.emit("payload_reduced", model=model, stage=stage, image_count=image_count, logical_call_id=logical_id)
                continue
            retryable = response is None or response.status_code in (408, 409, 429) or response.status_code >= 500 or error in ("invalid_json_object", "invalid_provider_response")
            if not retryable or attempt == 3:
                break
            delay = max(retry_after, (2 ** (attempt - 1)) + random.random() / 4)
            if self.clock() + delay >= self.deadline:
                break
            self.telemetry.emit("retry", logical_call_id=logical_id, attempt=attempt, reason=error, delay_ms=int(delay * 1000))
            while delay > 0:
                step = min(delay, 60.0)
                self.sleep(step)
                delay -= step
        raise GroqError(f"{stage} failed for {model}; error={error}; attempts={attempt}")
