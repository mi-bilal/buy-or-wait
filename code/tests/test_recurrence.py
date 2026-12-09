"""Synthetic recurrence support, arithmetic, calendar and invariance tests."""

from __future__ import annotations

import json
from datetime import date, timedelta
from decimal import Decimal

from buy_or_wait.models import FinancialEvent
from buy_or_wait.recurrence import add_month, estimate_amount, infer_series, occurrence_dates


def observation(index: int, day: date, amount: str = "100", description: str = "Recurring rent", category: str = "rent", direction: str = "debit") -> FinancialEvent:
    return FinancialEvent.model_validate_json(json.dumps({
        "event_id": f"event_{8000 + index}", "user_id": "user_8000", "event_type": "expense" if direction == "debit" else "income",
        "description": description, "category": category, "direction": direction,
        "amount": amount, "currency": "USD", "event_date": day.isoformat(), "settlement_date": day.isoformat(),
        "status": "settled", "linked_event_id": None, "flexibility": "fixed", "minimum_allowed_amount": None,
    }))


def test_monthly_requires_four_observations_and_recent_consecutive_cycles() -> None:
    history = tuple(observation(month, date(2030, month, 15)) for month in range(1, 5))
    assert not infer_series(history[:3], date(2030, 4, 1))
    assert len(infer_series(history, date(2030, 5, 1))) == 1
    assert not infer_series(history, date(2030, 6, 1))


def test_calendar_months_clamp_then_restore_anchor_day() -> None:
    assert add_month(date(2030, 1, 31)) == date(2030, 2, 28)
    assert add_month(date(2030, 2, 28), anchor_day=31) == date(2030, 3, 31)
    history = tuple(observation(index, day) for index, day in enumerate((date(2029, 12, 31), date(2030, 1, 31), date(2030, 2, 28), date(2030, 3, 31)), 1))
    series = infer_series(history, date(2030, 4, 1))[0]
    assert occurrence_dates(series, date(2030, 4, 1), date(2030, 6, 30)) == (date(2030, 4, 30), date(2030, 5, 31), date(2030, 6, 30))


def test_variable_rotating_descriptions_use_supported_cadence_and_recent_mean() -> None:
    history = tuple(observation(index, date(2030, 1, 1) + timedelta(days=7 * index), str(10 + index), f"Shop {index % 3}", "groceries") for index in range(10))
    series = infer_series(history, date(2030, 3, 8))[0]
    assert series.kind == "short_cadence"
    assert series.cadence_days == 7
    assert series.amount == Decimal("18.00")


def test_no_recurring_refund_or_investment_income() -> None:
    for category in ("refund", "investment_sale", "bonus", "reimbursement"):
        history = tuple(observation(month, date(2030, month, 15), category=category, direction="credit") for month in range(1, 5))
        assert not infer_series(history, date(2030, 5, 1))


def test_inference_independent_of_csv_order() -> None:
    history = tuple(observation(month, date(2030, month, 15)) for month in range(1, 5))
    assert infer_series(history, date(2030, 5, 1)) == infer_series(tuple(reversed(history)), date(2030, 5, 1))


def test_decimal_estimators_and_half_up_rounding() -> None:
    amounts = [Decimal("0.10"), Decimal("0.10"), Decimal("0.12")]
    assert estimate_amount(amounts, "mean_last_3") == Decimal("0.11")
    assert estimate_amount(amounts, "median_last_3") == Decimal("0.10")
    assert estimate_amount(amounts, "max_last_3") == Decimal("0.12")
    assert estimate_amount(amounts, "p75_recent") == Decimal("0.12")
