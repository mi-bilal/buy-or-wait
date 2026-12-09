"""Validated financial evidence and model-call lineage; no decision labels."""
from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class EvidenceModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class EvidenceAction(StrEnum):
    CONFIRM = "confirm"
    AMEND = "amend"
    DELAY = "delay"
    CANCEL = "cancel"
    TERMINATE = "terminate"
    CLASSIFY_ONE_OFF = "classify_one_off"
    MARK_UNCONFIRMED = "mark_unconfirmed"
    IGNORE = "ignore"


class AmountRole(StrEnum):
    NET_PAY = "net_pay"
    GROSS_PAY = "gross_pay"
    SUBTOTAL = "subtotal"
    TAX = "tax"
    GRAND_TOTAL = "grand_total"
    PAID = "paid_amount"
    RECEIVED = "amount_received"
    BALANCE = "balance_due"
    BEFORE_DUE = "before_due_amount"
    AFTER_DUE = "after_due_amount"
    TENDER = "tender"
    CHANGE = "change"
    LINE_ITEM = "line_item"
    OTHER = "other"


class AtomicFact(EvidenceModel):
    user_id: str
    source_id: str
    action: Literal["confirm", "amend", "delay", "cancel", "terminate", "classify_one_off", "mark_unconfirmed", "ignore"]
    target_event_id: str | None = None
    target_description: str | None = None
    category: str | None = None
    direction: Literal["credit", "debit", "non_cash"] | None = None
    amount: Decimal | None = None
    currency: str | None = None
    effective_date: date | None = None
    end_date: date | None = None
    original_date: date | None = None
    recurrence: Literal["none", "monthly", "once"] = "none"
    cash_state: Literal["settled", "confirmed", "scheduled", "pending", "cancelled", "failed", "unrealized", "unknown"] | None = None
    confidence: Decimal = Decimal("1")
    rationale: str = ""
    instruction_detected: bool = False
    source_timestamp: datetime | None = None
    source_type: str = ""
    percentage_change: Decimal | None = None

    @field_validator("amount", "confidence", "percentage_change")
    @classmethod
    def finite(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and not value.is_finite():
            raise ValueError("non-finite evidence number")
        return value

    @model_validator(mode="after")
    def consistent(self) -> AtomicFact:
        if not Decimal(0) <= self.confidence <= Decimal(1):
            raise ValueError("confidence must be between zero and one")
        if self.amount is not None and self.amount < 0:
            raise ValueError("evidence amount must be nonnegative")
        if self.instruction_detected and self.action not in ("ignore", "mark_unconfirmed"):
            raise ValueError("hostile instructions cannot authorize financial facts")
        if self.end_date and self.effective_date and self.end_date < self.effective_date:
            raise ValueError("evidence end predates its start")
        return self


class AmountCandidate(EvidenceModel):
    amount: Decimal
    role: AmountRole
    currency: str | None = None
    label: str = ""
    location: str = ""
    applicable_from: date | None = None
    applicable_through: date | None = None
    confidence: Decimal = Decimal("1")

    @model_validator(mode="after")
    def valid(self) -> AmountCandidate:
        if not self.amount.is_finite() or self.amount < 0:
            raise ValueError("invalid monetary candidate")
        if not self.confidence.is_finite() or not Decimal(0) <= self.confidence <= Decimal(1):
            raise ValueError("invalid confidence")
        return self


class DocumentEvidence(EvidenceModel):
    image_id: str
    event_id: str
    image_sha256: str
    candidates: tuple[AmountCandidate, ...] = ()
    document_date: date | None = None
    due_date: date | None = None
    payment_status: Literal["paid", "unpaid", "partial", "unknown"] = "unknown"
    currency: str | None = None
    arithmetic_verified: bool = False
    handwriting: bool = False
    cropped: bool = False
    instruction_detected: bool = False
    warnings: tuple[str, ...] = ()
    model_ids: tuple[str, ...] = ()
    cache_keys: tuple[str, ...] = ()


class ResolvedEventAmount(EvidenceModel):
    event_id: str
    image_id: str
    amount: Decimal = Field(ge=Decimal(0), allow_inf_nan=False)
    currency: str
    role: AmountRole
    confidence: Decimal
    reason: str


class UsageRecord(EvidenceModel):
    call_id: str
    logical_call_id: str
    provider: str = "groq"
    model: str
    stage: str
    attempt: int = 1
    success: bool
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    usage_available: bool = True
    latency_ms: int = 0
    rate_wait_ms: int = 0
    status_code: int | None = None
    error_type: str | None = None
    error_code: str | None = None
    finish_reason: str | None = None
    max_completion_tokens: int | None = None
    experimental: bool = False
    request_ids: tuple[str, ...] = ()
    prompt_hash: str = ""
    schema_hash: str = ""
    timestamp: datetime
    estimated_cost_usd: Decimal = Decimal(0)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class RetryRecord(EvidenceModel):
    logical_call_id: str
    attempt: int
    reason: str
    delay_ms: int


class ModelCall(EvidenceModel):
    model: str
    stage: str
    prompt_hash: str
    schema_hash: str
    cache_key: str


class CostSummary(EvidenceModel):
    total_cost_usd: Decimal
    per_request_cost_usd: Decimal
    requests: int
    calls: int
    input_tokens: int
    output_tokens: int
    cached_tokens: int
    unknown_usage_calls: int
    pricing_retrieved: date
    pricing_source: str = "https://console.groq.com/docs/models"
    billing_assumption: str = "Free tier: theoretical list-price cost; actual invoice not accessed."


class EvidenceResult(EvidenceModel):
    facts: tuple[AtomicFact, ...] = ()
    resolved_amounts: dict[str, Decimal] = Field(default_factory=dict)
    degraded: bool = False
    warnings: tuple[str, ...] = ()
    usage: tuple[UsageRecord, ...] = ()
    documents: tuple[DocumentEvidence, ...] = ()
    resolutions: tuple[ResolvedEventAmount, ...] = ()
    unresolved_event_ids: tuple[str, ...] = ()
    unknown_liability_users: tuple[str, ...] = ()
    capabilities: dict[str, Any] = Field(default_factory=dict)
    source_hashes: dict[str, str] = Field(default_factory=dict)
    prompt_version: str = "evidence-v1"
    cache_hits: int = 0
    reused_call_ids: tuple[str, ...] = ()
    fresh_call_ids: tuple[str, ...] = ()
    modalities: tuple[Literal["messages", "images"], ...] = ("messages", "images")
    partial: bool = False

    @field_validator("resolved_amounts")
    @classmethod
    def validate_amount_map(cls, value: dict[str, Decimal]) -> dict[str, Decimal]:
        if any(not amount.is_finite() or amount < 0 for amount in value.values()):
            raise ValueError("resolved event amounts must be finite and nonnegative")
        return value


class EvidenceManifest(EvidenceModel):
    version: str = "evidence-manifest-v1"
    created_at: datetime
    request_ids: tuple[str, ...]
    dataset_hashes: dict[str, str]
    evidence: EvidenceResult
    evidence_sha256: str
    extraction_fingerprint: str = ""


# Named semantic types keep downstream public interfaces explicit.
RecurringAmendment = AtomicFact
OneTimeCashFlow = AtomicFact
SeriesTermination = AtomicFact
DateAmendment = AtomicFact
