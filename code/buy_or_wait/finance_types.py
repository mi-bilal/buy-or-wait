"""Immutable, serializable financial computation and audit records."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .models import OutputRow


class FrozenFinancialModel(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class HistoryObservation(FrozenFinancialModel):
    event_id: str
    date: date
    amount: Decimal


class RecurringSeries(FrozenFinancialModel):
    series_id: str
    reference_event_id: str
    description: str
    category: str
    direction: Literal["debit", "credit"]
    currency: str
    kind: Literal["monthly", "short_cadence"]
    amount: Decimal
    last_date: date
    anchor_day: int
    cadence_days: int | None = None
    flexibility: str = "fixed"
    minimum_allowed_amount: Decimal | None = None
    observations: tuple[HistoryObservation, ...] = ()


class ProjectedCashFlow(FrozenFinancialModel):
    date: date
    amount: Decimal
    direction: Literal["debit", "credit"]
    category: str
    source: Literal["recurrence", "event", "evidence"]
    source_id: str
    series_id: str | None = None
    reference_event_id: str | None = None
    source_amount: Decimal | None = None
    source_currency: str | None = None
    fx_rate: Decimal = Decimal("1")
    reason: str = ""


class DailyLedgerPoint(FrozenFinancialModel):
    date: date
    credits: Decimal
    debits: Decimal
    balance: Decimal


class Forecast(FrozenFinancialModel):
    request_date: date
    horizon_end: date
    opening_balance: Decimal
    minimum_balance: Decimal
    currency: str
    series: tuple[RecurringSeries, ...]
    flows: tuple[ProjectedCashFlow, ...]
    ledger: tuple[DailyLedgerPoint, ...]
    unknown_liability: bool = False
    warnings: tuple[str, ...] = ()


class Payment(FrozenFinancialModel):
    date: date
    amount: Decimal = Field(gt=Decimal("0"))
    supplied_amount_text: str | None = None


class SpendingAction(FrozenFinancialModel):
    action: Literal["stop", "reduce_to"]
    event_id: str
    new_amount: Decimal | None = None


class CandidatePlan(FrozenFinancialModel):
    method: Literal["full_payment", "partial_payment", "installments", "wait"]
    payments: tuple[Payment, ...]
    actions: tuple[SpendingAction, ...] = ()
    payment_option_id: str | None = None
    total_payable: Decimal


class SimulationResult(FrozenFinancialModel):
    safe: bool
    minimum_projected_balance: Decimal
    minimum_balance_date: date
    total_spending_saved: Decimal
    violations: tuple[str, ...] = ()


class CandidateRejection(FrozenFinancialModel):
    method: str
    payment_option_id: str | None = None
    reason: str


class DecisionTrace(FrozenFinancialModel):
    output: OutputRow
    forecast: Forecast
    chosen_plan: CandidatePlan | None
    simulation: SimulationResult | None
    candidate_count: int
    rejected_count: int
    rejections: tuple[CandidateRejection, ...] = ()
    policy: str
    degraded: bool = False
    warnings: tuple[str, ...] = ()


class ValidationReport(FrozenFinancialModel):
    valid: bool
    checked_rows: int
    errors: tuple[str, ...] = ()
