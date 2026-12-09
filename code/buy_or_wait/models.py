"""Strict normalized domain types; CSV coercion belongs exclusively to loaders."""

from __future__ import annotations

import re
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

CENT = Decimal("0.01")
ZERO = Decimal("0")
UserId = Annotated[str, Field(pattern=r"^user_[0-9]+$")]
RequestId = Annotated[str, Field(pattern=r"^request_[0-9]+$")]
EventId = Annotated[str, Field(pattern=r"^event_[0-9]+$")]
MessageId = Annotated[str, Field(pattern=r"^message_[0-9]+$")]
ImageId = Annotated[str, Field(pattern=r"^image_[0-9]+$")]
PaymentOptionId = Annotated[str, Field(pattern=r"^payment_option_[0-9]+$")]
Amount = Annotated[Decimal, Field(ge=ZERO, allow_inf_nan=False)]


def quantize_money(value: Decimal) -> Decimal:
    if not isinstance(value, Decimal) or not value.is_finite():
        raise ValueError("Money must be a finite Decimal")
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def decimal_text(value: Decimal) -> str:
    text = format(value, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def numeric_id(value: str) -> int:
    match = re.search(r"([0-9]+)$", value)
    return int(match.group(1)) if match else 0


class FrozenModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, validate_default=True)


class Currency(StrEnum):
    INR = "INR"
    IDR = "IDR"
    ZAR = "ZAR"
    USD = "USD"
    EUR = "EUR"


class Direction(StrEnum):
    DEBIT = "debit"
    CREDIT = "credit"
    NON_CASH = "non_cash"


class EventStatus(StrEnum):
    SETTLED = "settled"
    PENDING = "pending"
    SCHEDULED = "scheduled"
    CANCELLED = "cancelled"
    FAILED = "failed"
    UNREALIZED = "unrealized"


class Flexibility(StrEnum):
    FIXED = "fixed"
    REDUCIBLE = "reducible"
    STOPPABLE = "stoppable"
    BOTH = "reducible_or_stoppable"


class EventType(StrEnum):
    EXPENSE = "expense"
    SUBSCRIPTION = "subscription"
    INCOME = "income"
    DEBT_PAYMENT = "debt_payment"
    INVESTMENT_PURCHASE = "investment_purchase"
    REFUND = "refund"
    INVESTMENT_VALUATION = "investment_valuation"
    INVESTMENT_SALE = "investment_sale"


class RequestType(StrEnum):
    PURCHASE = "purchase"
    TRAVEL = "travel"
    EDUCATION = "education"
    FAMILY_TRANSFER = "family_transfer"
    DEBT_REPAYMENT = "debt_repayment"
    INVESTMENT = "investment"
    HOUSING = "housing"
    EMERGENCY_EXPENSE = "emergency_expense"
    OTHER = "other"


class PaymentMethod(StrEnum):
    FULL = "full_payment"
    PARTIAL = "partial_payment"
    INSTALLMENTS = "installments"
    WAIT = "wait"
    NONE = "not_recommended"


class AffordabilityStatus(StrEnum):
    NOW = "affordable_now"
    PLAN = "affordable_with_plan"
    LATER = "affordable_later"
    NO = "not_affordable"


class Money(FrozenModel):
    amount: Amount
    currency: Currency


class FinancialProfile(FrozenModel):
    user_id: UserId
    home_currency: Currency
    current_available_balance: Amount
    minimum_balance_to_keep: Amount
    financial_priorities: tuple[str, ...]
    expense_categories_to_protect: tuple[str, ...]
    expense_categories_user_is_willing_to_reduce: tuple[str, ...]
    expense_categories_user_is_willing_to_stop: tuple[str, ...]
    payment_methods_user_will_consider: tuple[str, ...]
    max_installment_months: Annotated[int, Field(gt=0)] | None

    @model_validator(mode="after")
    def check_preferences(self) -> Self:
        allowed = {"full_payment", "partial_payment", "installments"}
        if not self.payment_methods_user_will_consider or not set(
            self.payment_methods_user_will_consider
        ) <= allowed:
            raise ValueError("Invalid payment preference")
        if ("installments" in self.payment_methods_user_will_consider) != (
            self.max_installment_months is not None
        ):
            raise ValueError("Installment preference and maximum term disagree")
        return self


class FinancialEvent(FrozenModel):
    event_id: EventId
    user_id: UserId
    event_type: EventType
    description: str
    category: str
    direction: Direction
    amount: Amount | None
    currency: Currency
    event_date: date
    settlement_date: date | None
    status: EventStatus
    linked_event_id: EventId | None
    flexibility: Flexibility
    minimum_allowed_amount: Amount | None

    @model_validator(mode="after")
    def conditional_fields(self) -> Self:
        if self.settlement_date is None and not (
            self.status == "unrealized" and self.direction == "non_cash"
        ):
            raise ValueError("Only unrealized non-cash rows may omit settlement_date")
        if self.flexibility in {"reducible", "reducible_or_stoppable"}:
            if self.minimum_allowed_amount is None:
                raise ValueError("Reducible event requires minimum_allowed_amount")
            if self.amount is not None and self.minimum_allowed_amount > self.amount:
                raise ValueError("Reduction floor exceeds event amount")
        return self


class Request(FrozenModel):
    request_id: RequestId
    user_id: UserId
    request_date: date
    request_type: RequestType
    requested_amount: Annotated[Decimal, Field(gt=ZERO, allow_inf_nan=False)]
    desired_completion_date: date
    allows_partial_payment: bool
    request_text: str

    @model_validator(mode="after")
    def deadline(self) -> Self:
        if self.desired_completion_date < self.request_date:
            raise ValueError("Completion deadline precedes request")
        return self


class PaymentOption(FrozenModel):
    payment_option_id: PaymentOptionId
    request_id: RequestId
    payment_method: Literal["full_payment", "installments"]
    payment_amount: Annotated[Decimal, Field(gt=ZERO, allow_inf_nan=False)]
    number_of_payments: Annotated[int, Field(gt=0)]
    first_payment_date: date
    payment_frequency_days: Annotated[int, Field(gt=0)] | None
    financing_fee: Amount
    total_payable_amount: Amount

    @model_validator(mode="after")
    def arithmetic(self) -> Self:
        if self.payment_amount * self.number_of_payments != self.total_payable_amount:
            raise ValueError("Payment schedule does not add to total_payable_amount")
        if self.payment_method == "full_payment":
            if self.number_of_payments != 1 or self.financing_fee != ZERO:
                raise ValueError("Full payment must have one payment and no fee")
            if self.payment_frequency_days is not None:
                raise ValueError("Full payment cannot have a recurring frequency")
        elif self.number_of_payments < 2 or self.payment_frequency_days is None:
            raise ValueError("Installments require multiple payments and a frequency")
        return self


class Message(FrozenModel):
    message_id: MessageId
    user_id: UserId
    request_id: RequestId | None
    related_event_id: EventId | None
    sent_at: datetime
    source_type: str
    message_text: str


class ImageLink(FrozenModel):
    image_id: ImageId
    user_id: UserId
    request_id: RequestId | None
    related_event_id: EventId | None


class ExchangeRate(FrozenModel):
    rate_date: date
    from_currency: Currency
    to_currency: Currency
    rate: Annotated[Decimal, Field(gt=ZERO, allow_inf_nan=False)]


OUTPUT_COLUMNS = (
    "request_id", "amount_safe_to_pay", "affordability_status", "recommended_payment_method",
    "payment_plan", "earliest_date_for_full_payment", "spending_changes_needed",
    "decision_explanation",
)


class OutputRow(FrozenModel):
    request_id: RequestId
    amount_safe_to_pay: Amount
    affordability_status: Literal[
        "affordable_now", "affordable_with_plan", "affordable_later", "not_affordable"
    ]
    recommended_payment_method: Literal[
        "full_payment", "partial_payment", "installments", "wait", "not_recommended"
    ]
    payment_plan: str
    earliest_date_for_full_payment: date | None
    spending_changes_needed: str
    decision_explanation: Annotated[str, Field(min_length=1, max_length=1000)]

    @model_validator(mode="after")
    def syntax(self) -> Self:
        if self.payment_plan != "none":
            if not re.fullmatch(r"\d{4}-\d{2}-\d{2}:[0-9]+(?:\.[0-9]+)?(?:\|\d{4}-\d{2}-\d{2}:[0-9]+(?:\.[0-9]+)?)*", self.payment_plan):
                raise ValueError("Invalid payment plan grammar")
        if self.spending_changes_needed != "none":
            parts = self.spending_changes_needed.split("|")
            if len(parts) > 3 or any(not re.fullmatch(
                r"(?:stop:event_[0-9]+|reduce_to:event_[0-9]+:[0-9]+(?:\.[0-9]+)?)", p
            ) for p in parts):
                raise ValueError("Invalid spending action grammar")
        return self

    def csv_dict(self) -> dict[str, str]:
        return {
            "request_id": self.request_id,
            "amount_safe_to_pay": decimal_text(self.amount_safe_to_pay),
            "affordability_status": self.affordability_status,
            "recommended_payment_method": self.recommended_payment_method,
            "payment_plan": self.payment_plan,
            "earliest_date_for_full_payment": (
                self.earliest_date_for_full_payment.isoformat()
                if self.earliest_date_for_full_payment is not None else ""
            ),
            "spending_changes_needed": self.spending_changes_needed,
            "decision_explanation": self.decision_explanation,
        }


class DatasetBundle(FrozenModel):
    path: Path
    profiles: dict[str, FinancialProfile]
    events: tuple[FinancialEvent, ...]
    requests: tuple[Request, ...]
    sample_requests: tuple[Request, ...]
    payment_options: tuple[PaymentOption, ...]
    messages: tuple[Message, ...]
    images: tuple[ImageLink, ...]
    exchange_rates: tuple[ExchangeRate, ...]
    hashes: dict[str, str]
    template_order: tuple[str, ...]

    @property
    def all_requests(self) -> tuple[Request, ...]:
        return self.requests + self.sample_requests
