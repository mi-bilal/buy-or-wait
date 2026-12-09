"""Independent output parsing and simulation: never trusts optimizer verdicts."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path

from pydantic import ValidationError

from .engine import build_forecast
from .evidence_types import EvidenceResult
from .finance_types import Forecast, Payment, SpendingAction, ValidationReport
from .models import OUTPUT_COLUMNS, DatasetBundle, OutputRow, Request

ZERO = Decimal("0")


def parse_payment_plan(value: str) -> tuple[Payment, ...]:
    if value == "none":
        return ()
    payments: list[Payment] = []
    for component in value.split("|"):
        day, amount = component.split(":")
        parsed = Decimal(amount)
        if not parsed.is_finite() or parsed <= ZERO:
            raise ValueError("Plan amounts must be finite and positive")
        payments.append(Payment(date=date.fromisoformat(day), amount=parsed))
    if any(left.date > right.date for left, right in zip(payments, payments[1:], strict=False)):
        raise ValueError("Plan is not chronological")
    return tuple(payments)


def parse_spending_actions(value: str) -> tuple[SpendingAction, ...]:
    if value == "none":
        return ()
    actions: list[SpendingAction] = []
    for component in value.split("|"):
        parts = component.split(":")
        if len(parts) == 2 and parts[0] == "stop":
            actions.append(SpendingAction(action="stop", event_id=parts[1]))
        elif len(parts) == 3 and parts[0] == "reduce_to":
            amount = Decimal(parts[2])
            if not amount.is_finite() or amount < ZERO:
                raise ValueError("Reduction amount must be finite and nonnegative")
            actions.append(SpendingAction(action="reduce_to", event_id=parts[1], new_amount=amount))
        else:
            raise ValueError("Invalid spending change")
    if len(actions) > 3 or len({action.event_id for action in actions}) != len(actions):
        raise ValueError("Spending changes exceed three or conflict on one event")
    return tuple(actions)


def _independent_balances(
    forecast: Forecast, payments: Sequence[Payment] = (), actions: Sequence[SpendingAction] = (),
) -> tuple[tuple[date, Decimal], ...]:
    """Rebuild dates and cash totals without using make_ledger/simulate_plan."""
    action_map = {action.event_id: action for action in actions}
    delta: dict[date, Decimal] = {}
    for flow in forecast.flows:
        amount = flow.amount
        change = action_map.get(flow.reference_event_id or "")
        if change is not None and flow.source == "recurrence" and flow.direction == "debit":
            if change.action == "stop":
                amount = ZERO
            else:
                replacement = ((change.new_amount or ZERO) * flow.fx_rate).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
                amount = min(amount, replacement)
        signed = amount if flow.direction == "credit" else -amount
        delta[flow.date] = delta.get(flow.date, ZERO) + signed
    for payment in payments:
        delta[payment.date] = delta.get(payment.date, ZERO) - payment.amount
    result: list[tuple[date, Decimal]] = []
    balance = forecast.opening_balance
    for offset in range((forecast.horizon_end - forecast.request_date).days + 1):
        when = forecast.request_date + timedelta(days=offset)
        balance += delta.get(when, ZERO)
        result.append((when, balance))
    return tuple(result)


def validate_decision(
    bundle: DatasetBundle, request: Request, evidence: EvidenceResult,
    output: OutputRow, policy: str = "mean_last_3",
) -> ValidationReport:
    errors: list[str] = []
    prefix = request.request_id
    try:
        OutputRow.model_validate(output.model_dump())
    except ValidationError as exc:
        return ValidationReport(valid=False, checked_rows=1, errors=(f"{prefix}:output_schema:{exc.error_count()}_errors",))
    if output.request_id != request.request_id:
        errors.append("request_id_mismatch")
    if not ZERO <= output.amount_safe_to_pay <= request.requested_amount:
        errors.append("safe_amount_out_of_bounds")
    try:
        payments = parse_payment_plan(output.payment_plan)
        actions = parse_spending_actions(output.spending_changes_needed)
    except (ValueError, InvalidOperation) as exc:
        return ValidationReport(valid=False, checked_rows=1, errors=(f"{prefix}:parse:{exc}",))
    forecast = build_forecast(bundle, request, evidence, policy)
    profile = bundle.profiles[request.user_id]
    baseline = _independent_balances(forecast)
    expected_safe = ZERO if forecast.unknown_liability else min(
        request.requested_amount,
        max(ZERO, min(balance - profile.minimum_balance_to_keep for _, balance in baseline)),
    )
    if output.amount_safe_to_pay != expected_safe:
        errors.append("safe_amount_does_not_match_baseline")
    expected_earliest = None
    if not forecast.unknown_liability:
        for index, (when, _) in enumerate(baseline):
            if all(balance - request.requested_amount >= profile.minimum_balance_to_keep for _, balance in baseline[index:]):
                expected_earliest = when
                break
    if output.earliest_date_for_full_payment != expected_earliest:
        errors.append("earliest_full_date_does_not_match_baseline")
    method = output.recommended_payment_method
    if method == "not_recommended":
        if payments or actions or output.affordability_status != "not_affordable":
            errors.append("invalid_not_recommended_fields")
    else:
        if not payments:
            errors.append("recommended_plan_is_empty")
        if forecast.unknown_liability:
            errors.append("recommended_plan_has_unresolved_liability")
        if any(payment.date < request.request_date or payment.date > min(request.desired_completion_date, forecast.horizon_end) for payment in payments):
            errors.append("payment_outside_eligible_dates")
        if method in {"full_payment", "partial_payment", "installments"} and method not in profile.payment_methods_user_will_consider:
            errors.append("payment_method_not_accepted")
        total = sum((payment.amount for payment in payments), ZERO)
        if method in {"full_payment", "wait"}:
            if len(payments) != 1 or total != request.requested_amount:
                errors.append("full_payment_arithmetic")
            if method == "full_payment" and payments and payments[0].date != request.request_date:
                errors.append("full_payment_not_today")
            if method == "wait":
                if "full_payment" not in profile.payment_methods_user_will_consider or actions or not payments or payments[0].date != expected_earliest or payments[0].date <= request.request_date:
                    errors.append("invalid_wait_plan")
        elif method == "partial_payment":
            expected = ((request.request_date, output.amount_safe_to_pay), (expected_earliest, request.requested_amount - output.amount_safe_to_pay))
            actual = tuple((payment.date, payment.amount) for payment in payments)
            if not request.allows_partial_payment or not ZERO < output.amount_safe_to_pay < request.requested_amount or actual != expected or total != request.requested_amount:
                errors.append("invalid_partial_payment")
        elif method == "installments":
            matching = []
            for option in bundle.payment_options:
                if option.request_id != request.request_id or option.payment_method != "installments":
                    continue
                schedule = tuple((option.first_payment_date + timedelta(days=index * (option.payment_frequency_days or 0)), option.payment_amount) for index in range(option.number_of_payments))
                if schedule == tuple((payment.date, payment.amount) for payment in payments) and total == option.total_payable_amount:
                    matching.append(option)
            if not matching:
                errors.append("installments_do_not_match_supplied_option")
            elif not any(profile.max_installment_months is not None and option.number_of_payments <= profile.max_installment_months for option in matching):
                errors.append("installments_exceed_term_cap")
        expected_status = "affordable_later" if method == "wait" else ("affordable_now" if method == "full_payment" and not actions else "affordable_with_plan")
        if output.affordability_status != expected_status:
            errors.append("affordability_status_mismatch")
        if output.affordability_status == "affordable_now" and expected_earliest != request.request_date:
            errors.append("affordable_now_without_full_capacity")
    series_map = {series.reference_event_id: series for series in forecast.series}
    for action in actions:
        series = series_map.get(action.event_id)
        if series is None or series.direction != "debit":
            errors.append("spending_action_is_not_recurring_expense")
            continue
        if series.category in profile.expense_categories_to_protect:
            errors.append("spending_action_changes_protected_category")
        if action.action == "stop":
            if series.flexibility not in {"stoppable", "reducible_or_stoppable"} or series.category not in profile.expense_categories_user_is_willing_to_stop:
                errors.append("stopping_not_permitted")
        elif series.flexibility not in {"reducible", "reducible_or_stoppable"} or series.category not in profile.expense_categories_user_is_willing_to_reduce or series.minimum_allowed_amount is None or action.new_amount != series.minimum_allowed_amount or action.new_amount >= series.amount:
            errors.append("reduction_not_permitted_or_not_at_supplied_minimum")
    if payments and any(balance < profile.minimum_balance_to_keep for _, balance in _independent_balances(forecast, payments, actions)):
        errors.append("plan_breaches_minimum_balance")
    return ValidationReport(valid=not errors, checked_rows=1, errors=tuple(f"{prefix}:{error}" for error in errors))


def validate_output_rows(
    bundle: DatasetBundle, requests: Sequence[Request], evidence: EvidenceResult,
    rows: Sequence[OutputRow], policy: str = "mean_last_3",
) -> ValidationReport:
    errors: list[str] = []
    if len(rows) != len(requests):
        errors.append("output_row_count_mismatch")
    if tuple(row.request_id for row in rows) != tuple(request.request_id for request in requests):
        errors.append("output_request_order_mismatch")
    if len({row.request_id for row in rows}) != len(rows):
        errors.append("duplicate_output_request_id")
    by_id = {request.request_id: request for request in requests}
    for row in rows:
        request = by_id.get(row.request_id)
        if request is not None:
            errors.extend(validate_decision(bundle, request, evidence, row, policy).errors)
    return ValidationReport(valid=not errors, checked_rows=len(rows), errors=tuple(errors))


def read_output_csv(path: Path) -> tuple[OutputRow, ...]:
    """Read the final CSV through an independent exact-header parser."""
    rows: list[OutputRow] = []
    with path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != OUTPUT_COLUMNS:
            raise ValueError("Output header does not match required schema")
        for raw in reader:
            if None in raw or any(value is None for value in raw.values()):
                raise ValueError("Malformed output CSV row")
            rows.append(OutputRow.model_validate({
                **raw, "amount_safe_to_pay": Decimal(raw["amount_safe_to_pay"]),
                "earliest_date_for_full_payment": date.fromisoformat(raw["earliest_date_for_full_payment"]) if raw["earliest_date_for_full_payment"] else None,
            }))
    return tuple(rows)
