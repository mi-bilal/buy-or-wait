"""Synthetic safety, preference, lifecycle and independent-auditor tests."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from buy_or_wait.engine import analyze_request, build_forecast, calculate_capacity
from buy_or_wait.evidence_types import AtomicFact, EvidenceResult
from buy_or_wait.models import (
    Currency,
    DatasetBundle,
    ExchangeRate,
    FinancialEvent,
    FinancialProfile,
    PaymentOption,
    Request,
)
from buy_or_wait.validation import validate_decision

D = Decimal
START = date(2030, 5, 1)


def profile(balance: str = "1000", floor: str = "100", preferences: tuple[str, ...] = ("full_payment",)) -> FinancialProfile:
    return FinancialProfile.model_validate_json(json.dumps({
        "user_id": "user_9000", "home_currency": "USD", "current_available_balance": balance,
        "minimum_balance_to_keep": floor, "financial_priorities": [], "expense_categories_to_protect": ["rent"],
        "expense_categories_user_is_willing_to_reduce": ["streaming"],
        "expense_categories_user_is_willing_to_stop": ["streaming"],
        "payment_methods_user_will_consider": preferences,
        "max_installment_months": 3 if "installments" in preferences else None,
    }))


def request(amount: str = "400", partial: bool = False, deadline_days: int = 60) -> Request:
    return Request.model_validate_json(json.dumps({
        "user_id": "user_9000", "request_id": "request_9000", "request_date": START.isoformat(),
        "request_type": "purchase", "requested_amount": amount,
        "desired_completion_date": (START + timedelta(days=deadline_days)).isoformat(),
        "allows_partial_payment": partial, "request_text": "Synthetic purchase",
    }))


def event(
    index: int, when: date, amount: str | None, *, direction: str = "debit",
    status: str = "settled", category: str = "rent", description: str = "Monthly rent",
    flexibility: str = "fixed", minimum: str | None = None, linked: str | None = None,
) -> FinancialEvent:
    return FinancialEvent.model_validate_json(json.dumps({
        "event_id": f"event_{9000 + index}", "user_id": "user_9000", "event_type": "income" if direction == "credit" else "expense",
        "description": description, "category": category, "direction": direction,
        "amount": amount, "currency": "USD", "event_date": when.isoformat(), "settlement_date": when.isoformat(),
        "status": status, "linked_event_id": linked, "flexibility": flexibility, "minimum_allowed_amount": minimum,
    }))


def bundle(
    financial_profile: FinancialProfile | None = None, current_request: Request | None = None,
    events: tuple[FinancialEvent, ...] = (), options: tuple[PaymentOption, ...] = (),
) -> DatasetBundle:
    current_profile = financial_profile or profile()
    current_request = current_request or request()
    return DatasetBundle(path=Path("synthetic"), profiles={current_profile.user_id: current_profile}, events=events,
                         requests=(current_request,), sample_requests=(), payment_options=options,
                         messages=(), images=(), exchange_rates=(), hashes={}, template_order=(current_request.request_id,))


def test_opening_snapshot_does_not_replay_settled_history() -> None:
    data = bundle(events=(event(1, START - timedelta(days=10), "900"),))
    trace = analyze_request(data, data.requests[0], EvidenceResult())
    assert trace.output.amount_safe_to_pay == D("400")
    assert trace.output.affordability_status == "affordable_now"
    assert len(trace.forecast.ledger) == 91
    assert validate_decision(data, data.requests[0], EvidenceResult(), trace.output).valid


def test_pending_debit_reserved_credit_failed_and_cancelled_ignored() -> None:
    future = START + timedelta(days=2)
    events = (
        event(1, future, "700", status="pending"),
        event(2, future, "10000", direction="credit", status="pending", category="salary"),
        event(3, future, "10000", status="failed"), event(4, future, "10000", status="cancelled"),
    )
    data = bundle(events=events)
    trace = analyze_request(data, data.requests[0], EvidenceResult())
    assert trace.output.amount_safe_to_pay == D("200")
    assert trace.output.recommended_payment_method == "not_recommended"
    assert len(trace.forecast.flows) == 1


@pytest.mark.parametrize("state", ["pending", "scheduled"])
def test_overdue_unsettled_debit_is_reserved_on_request_date(state: str) -> None:
    data = bundle(events=(event(1, START - timedelta(days=3), "700", status=state),))
    trace = analyze_request(data, data.requests[0], EvidenceResult())
    assert [(flow.date, flow.amount) for flow in trace.forecast.flows] == [(START, D("700"))]
    assert trace.output.amount_safe_to_pay == D("200")
    assert validate_decision(data, data.requests[0], EvidenceResult(), trace.output).valid


@pytest.mark.parametrize("state", ["pending", "scheduled", "settled"])
def test_overdue_credit_is_never_counted_as_new_request_day_income(state: str) -> None:
    data = bundle(events=(event(1, START - timedelta(days=3), "10000", status=state, direction="credit", category="salary"),))
    forecast = build_forecast(data, data.requests[0], EvidenceResult())
    assert not forecast.flows
    assert forecast.ledger[0].balance == D("1000")


def test_explicit_cancellation_or_settlement_closes_overdue_debit() -> None:
    overdue = event(1, START - timedelta(days=3), "700", status="pending")
    data = bundle(events=(overdue,))
    for action, state in (("cancel", "cancelled"), ("confirm", "settled")):
        fact = AtomicFact.model_validate_json(json.dumps({"user_id": "user_9000", "source_id": "message_9000",
                                                         "target_event_id": overdue.event_id, "action": action,
                                                         "cash_state": state, "amount": "700", "direction": "debit",
                                                         "effective_date": START.isoformat()}))
        assert not build_forecast(data, data.requests[0], EvidenceResult(facts=(fact,))).flows


def test_overdue_foreign_debit_uses_original_dated_fx_not_request_day_rate() -> None:
    original_date = START - timedelta(days=3)
    overdue = event(1, original_date, "100", status="pending").model_copy(update={"currency": Currency.EUR})
    rates = (ExchangeRate(rate_date=original_date, from_currency=Currency.EUR, to_currency=Currency.USD, rate=D("1.10")),
             ExchangeRate(rate_date=START, from_currency=Currency.EUR, to_currency=Currency.USD, rate=D("2.00")))
    data = bundle(events=(overdue,)).model_copy(update={"exchange_rates": rates})
    forecast = build_forecast(data, data.requests[0], EvidenceResult())
    assert [(flow.date, flow.amount, flow.fx_rate) for flow in forecast.flows] == [(START, D("110"), D("1.10"))]


def test_settled_request_date_cash_flows_are_already_in_opening_balance() -> None:
    data = bundle(events=(event(1, START, "700"), event(2, START, "500", direction="credit", category="salary")))
    forecast = build_forecast(data, data.requests[0], EvidenceResult())
    assert not forecast.flows
    assert all(point.balance == D("1000") for point in forecast.ledger)


def test_missing_future_foreign_salary_rate_is_excluded_and_marks_trace_degraded() -> None:
    salary = event(1, START + timedelta(days=3), "500", direction="credit", category="salary", status="scheduled").model_copy(update={"currency": Currency.EUR})
    inverse_only = ExchangeRate(rate_date=salary.settlement_date, from_currency=Currency.USD, to_currency=Currency.EUR, rate=D("0.5"))
    data = bundle(events=(salary,)).model_copy(update={"exchange_rates": (inverse_only,)})
    trace = analyze_request(data, data.requests[0], EvidenceResult())
    assert not trace.forecast.flows
    assert trace.degraded
    assert any(warning.startswith("missing_projected_fx:") for warning in trace.warnings)


def test_same_day_credit_debit_are_netted_before_floor_check() -> None:
    events = (event(1, START, "1200", status="scheduled"),
              event(2, START, "1000", direction="credit", status="scheduled", category="salary"))
    data = bundle(events=events)
    trace = analyze_request(data, data.requests[0], EvidenceResult())
    assert trace.output.recommended_payment_method == "full_payment"
    assert trace.simulation is not None and trace.simulation.minimum_projected_balance == D("400")


def test_day_ninety_inclusive_liability_limits_capacity() -> None:
    data = bundle(events=(event(1, START + timedelta(days=90), "650", status="scheduled"),))
    assert analyze_request(data, data.requests[0], EvidenceResult()).output.amount_safe_to_pay == D("250")


def test_partial_plan_has_required_dates_and_exact_sum() -> None:
    req = request("500", partial=True)
    salary_day = START + timedelta(days=10)
    data = bundle(profile("300", preferences=("partial_payment",)), req,
                  (event(1, salary_day, "500", direction="credit", status="scheduled", category="salary"),))
    trace = analyze_request(data, req, EvidenceResult())
    assert trace.output.payment_plan == f"{START}:200|{salary_day}:300"
    assert trace.output.affordability_status == "affordable_with_plan"
    assert validate_decision(data, req, EvidenceResult(), trace.output).valid


def test_capacity_ignores_payment_preference_and_wait_respects_deadline() -> None:
    req = request("500", deadline_days=5)
    data = bundle(profile("300"), req, (event(1, START + timedelta(days=10), "500", direction="credit", status="scheduled", category="salary"),))
    output = analyze_request(data, req, EvidenceResult()).output
    assert output.recommended_payment_method == "not_recommended"
    assert output.earliest_date_for_full_payment == START + timedelta(days=10)


def test_installment_schedule_and_numeric_option_tie() -> None:
    def option(index: int) -> PaymentOption:
        return PaymentOption(payment_option_id=f"payment_option_{index}", request_id="request_9000",
                             payment_method="installments", payment_amount=D("200"), number_of_payments=2,
                             first_payment_date=START, payment_frequency_days=30, financing_fee=D("0"), total_payable_amount=D("400"))
    data = bundle(profile(preferences=("installments",)), options=(option(100), option(99)))
    trace = analyze_request(data, data.requests[0], EvidenceResult())
    assert trace.output.earliest_date_for_full_payment == START
    assert trace.output.affordability_status == "affordable_with_plan"
    assert trace.chosen_plan is not None and trace.chosen_plan.payment_option_id == "payment_option_99"
    assert validate_decision(data, data.requests[0], EvidenceResult(), trace.output).valid


def test_reduction_enables_full_payment_but_safe_amount_remains_baseline() -> None:
    events = tuple(event(index, date(2030, month, 5), "100", category="streaming", description="Streaming plan",
                         flexibility="reducible_or_stoppable", minimum="10") for index, month in enumerate(range(1, 5), 1))
    data = bundle(profile("700"), request("500"), events)
    trace = analyze_request(data, data.requests[0], EvidenceResult())
    assert trace.output.amount_safe_to_pay == D("300")
    assert trace.output.affordability_status == "affordable_with_plan"
    assert trace.output.spending_changes_needed == "reduce_to:event_9004:10"
    assert validate_decision(data, data.requests[0], EvidenceResult(), trace.output).valid


def test_unknown_future_liability_never_becomes_zero() -> None:
    data = bundle(events=(event(1, START + timedelta(days=1), None, status="pending"),))
    trace = analyze_request(data, data.requests[0], EvidenceResult(degraded=True))
    assert trace.forecast.unknown_liability
    assert trace.output.amount_safe_to_pay == 0
    assert trace.output.recommended_payment_method == "not_recommended"


def test_future_evidence_salary_and_hostile_instruction() -> None:
    salary = AtomicFact(user_id="user_9000", source_id="message_9000", action="confirm", category="salary",
                        direction="credit", amount=D("500"), currency="USD", effective_date=START + timedelta(days=5),
                        recurrence="once", cash_state="confirmed")
    hostile = AtomicFact(user_id="user_9000", source_id="message_9001", action="ignore", amount=D("10000"),
                         instruction_detected=True)
    data = bundle(profile("300"), request("500"))
    trace = analyze_request(data, data.requests[0], EvidenceResult(facts=(salary, hostile)))
    assert trace.output.recommended_payment_method == "wait"
    assert trace.output.earliest_date_for_full_payment == salary.effective_date


def test_first_payroll_and_confirmed_regular_salary_support_ongoing_job() -> None:
    data = bundle(events=(event(1, date(2030, 4, 15), "100", direction="credit", category="salary", description="Prorated first salary"),
                          event(2, date(2030, 5, 15), "200", direction="credit", category="salary", description="Next confirmed salary", status="scheduled")))
    forecast = build_forecast(data, data.requests[0], EvidenceResult())
    salaries = [flow for flow in forecast.flows if flow.category == "salary"]
    assert [(flow.date, flow.amount) for flow in salaries] == [(date(2030, month, 15), D("200")) for month in (5, 6, 7)]


def test_two_regular_payrolls_and_employer_confirmation_support_ongoing_salary() -> None:
    history = tuple(event(month, date(2030, month, 15), "200", direction="credit", category="salary", description="First-job payroll") for month in (3, 4))
    confirmation = AtomicFact(user_id="user_9000", source_id="message_9000", source_type="employer", action="confirm", category="salary",
                              direction="credit", amount=D("200"), currency="USD", effective_date=date(2030, 5, 15), recurrence="once", cash_state="confirmed")
    data = bundle(events=history)
    forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(confirmation,)))
    assert [(flow.date, flow.amount) for flow in forecast.flows] == [(date(2030, month, 15), D("200")) for month in (5, 6, 7)]


@pytest.mark.parametrize("change", ["amount", "source", "cadence", "only_one_history", "end_date", "different_series"])
def test_one_time_salary_confirmation_does_not_bootstrap_without_matching_history(change: str) -> None:
    history = tuple(event(month, date(2030, month, 15), "200", direction="credit", category="salary", description="First-job payroll") for month in (3, 4))
    confirmation = AtomicFact(user_id="user_9000", source_id="message_9000", source_type="employer", action="confirm", category="salary",
                              direction="credit", amount=D("200"), currency="USD", effective_date=date(2030, 5, 15), recurrence="once", cash_state="confirmed")
    if change == "amount":
        confirmation = confirmation.model_copy(update={"amount": D("250")})
    elif change == "source":
        confirmation = confirmation.model_copy(update={"source_type": "service_provider"})
    elif change == "cadence":
        confirmation = confirmation.model_copy(update={"effective_date": date(2030, 5, 25)})
    elif change == "end_date":
        confirmation = confirmation.model_copy(update={"end_date": date(2030, 5, 15)})
    elif change == "different_series":
        confirmation = confirmation.model_copy(update={"target_description": "Different employer payroll"})
    else:
        history = history[-1:]
    data = bundle(events=history)
    forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(confirmation,)))
    assert len(forecast.flows) == 1
    assert forecast.flows[0].source == "evidence"


def test_employer_delay_moves_original_occurrence_instead_of_adding_income() -> None:
    history = tuple(event(month, date(2030, month, 15), "200", category="salary", direction="credit", description="Payroll") for month in range(1, 5))
    delayed = AtomicFact(user_id="user_9000", source_id="message_9000", action="delay", category="salary", direction="credit",
                         original_date=date(2030, 5, 15), effective_date=date(2030, 5, 23), recurrence="once", cash_state="confirmed")
    data = bundle(events=history)
    forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(delayed,)))
    assert [flow.date for flow in forecast.flows if flow.direction == "credit"] == [date(2030, 5, 23), date(2030, 6, 15), date(2030, 7, 15)]
    without_original = delayed.model_copy(update={"original_date": None})
    assert build_forecast(data, data.requests[0], EvidenceResult(facts=(without_original,))).flows == forecast.flows


def test_explicit_cancel_removes_linked_pending_duplicate_without_dedup_assumption() -> None:
    data = bundle(events=(event(1, START - timedelta(days=3), "50"),
                          event(2, START + timedelta(days=3), "50", status="pending", linked="event_9001")))
    cancelled = AtomicFact(user_id="user_9000", source_id="message_9000", target_event_id="event_9002", action="cancel", cash_state="cancelled")
    assert len(build_forecast(data, data.requests[0], EvidenceResult()).flows) == 1
    assert len(build_forecast(data, data.requests[0], EvidenceResult(facts=(cancelled,))).flows) == 0


def test_pending_salary_is_not_reintroduced_by_inferred_recurrence() -> None:
    history = tuple(event(month, date(2030, month, 15), "200", category="salary", direction="credit", description="Payroll") for month in range(1, 5))
    pending = event(5, date(2030, 5, 15), "200", category="salary", direction="credit", description="Payroll", status="pending")
    data = bundle(events=history + (pending,))
    forecast = build_forecast(data, data.requests[0], EvidenceResult())
    assert [flow.date for flow in forecast.flows if flow.direction == "credit"] == [date(2030, 6, 15), date(2030, 7, 15)]


def test_explicit_confirmation_overrides_older_pending_credit_state() -> None:
    pending = event(1, date(2030, 5, 15), "200", category="salary", direction="credit", status="pending")
    confirmed = AtomicFact(user_id="user_9000", source_id="message_9000", target_event_id=pending.event_id, action="confirm", cash_state="confirmed")
    data = bundle(events=(pending,))
    forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(confirmed,)))
    assert [(flow.date, flow.amount) for flow in forecast.flows] == [(date(2030, 5, 15), D("200"))]


def test_future_timestamp_and_unknown_income_amendment_cannot_inflate_forecast() -> None:
    history = tuple(event(month, date(2030, month, 15), "200", category="salary", direction="credit", description="Payroll") for month in range(1, 5))
    future = AtomicFact(user_id="user_9000", source_id="message_9000", action="amend", category="salary", direction="credit", amount=D("10000"),
                        recurrence="monthly", cash_state="confirmed", source_timestamp=datetime(2030, 5, 2, tzinfo=UTC))
    uncertain = future.model_copy(update={"source_timestamp": None, "cash_state": "unknown"})
    data = bundle(events=history)
    forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(future, uncertain)))
    assert all(flow.amount == D("200") for flow in forecast.flows)


def test_one_time_salary_amendment_does_not_inflate_later_explicit_payroll() -> None:
    history = tuple(event(month, date(2030, month, 15), "200", category="salary", direction="credit", description="Payroll") for month in range(1, 5))
    upcoming = tuple(event(month, date(2030, month, 15), "200", category="salary", direction="credit", description="Next confirmed salary", status="scheduled") for month in (5, 6))
    one_time = AtomicFact(user_id="user_9000", source_id="message_9000", action="amend", category="salary", direction="credit", amount=D("500"),
                          effective_date=date(2030, 5, 15), recurrence="once", cash_state="confirmed")
    data = bundle(events=history + upcoming)
    forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(one_time,)))
    assert [(flow.date, flow.amount) for flow in forecast.flows] == [(date(2030, 5, 15), D("500")), (date(2030, 6, 15), D("200")), (date(2030, 7, 15), D("200"))]


def test_non_recurring_amendment_is_never_extended_to_every_future_month() -> None:
    history = tuple(event(month, date(2030, month, 15), "200", category="salary", direction="credit", description="Payroll") for month in range(1, 5))
    one_time = AtomicFact(user_id="user_9000", source_id="message_9000", action="amend", category="salary", direction="credit", amount=D("500"),
                          effective_date=date(2030, 5, 15), recurrence="none", cash_state="confirmed")
    data = bundle(events=history)
    forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(one_time,)))
    assert [flow.amount for flow in forecast.flows] == [D("500"), D("200"), D("200")]


def test_conflicting_sources_use_safer_amount_not_newer_unrelated_source() -> None:
    history = tuple(event(month, date(2030, month, 15), "200", category="salary", direction="credit", description="Payroll") for month in range(1, 5))
    earlier = AtomicFact(user_id="user_9000", source_id="message_9000", action="amend", category="salary", direction="credit", amount=D("100"),
                         effective_date=date(2030, 5, 15), recurrence="monthly", cash_state="confirmed", source_type="employer",
                         source_timestamp=datetime(2030, 4, 28, tzinfo=UTC))
    later = earlier.model_copy(update={"source_id": "message_9001", "source_type": "service_provider", "amount": D("500"),
                                       "source_timestamp": datetime(2030, 4, 29, tzinfo=UTC)})
    data = bundle(events=history)
    forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(earlier, later)))
    assert all(flow.amount == D("100") for flow in forecast.flows)
    same_source = later.model_copy(update={"source_type": "employer"})
    newer_forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(earlier, same_source)))
    assert all(flow.amount == D("500") for flow in newer_forecast.flows)
    settled = later.model_copy(update={"cash_state": "settled"})
    settled_forecast = build_forecast(data, data.requests[0], EvidenceResult(facts=(earlier, settled)))
    assert all(flow.amount == D("500") for flow in settled_forecast.flows)


def test_foreign_cash_flow_uses_exact_dated_directional_fx_and_half_up() -> None:
    day = START + timedelta(days=1)
    liability = event(1, day, "12.35", status="pending").model_copy(update={"currency": Currency.EUR})
    data = bundle(events=(liability,))
    rate = ExchangeRate(rate_date=day, from_currency=Currency.EUR, to_currency=Currency.USD, rate=D("1.23"))
    data = data.model_copy(update={"exchange_rates": (rate,)})
    forecast = build_forecast(data, data.requests[0], EvidenceResult())
    assert forecast.flows[0].amount == D("15.19")
    wrong_day = data.model_copy(update={"exchange_rates": (rate.model_copy(update={"rate_date": day - timedelta(days=1)}),)})
    assert build_forecast(wrong_day, data.requests[0], EvidenceResult()).unknown_liability


def test_protected_recurring_expense_cannot_be_stopped_even_if_category_allowed() -> None:
    history = tuple(event(month, date(2030, month, 5), "100", category="rent", flexibility="stoppable") for month in range(1, 5))
    protected = profile("700").model_copy(update={"expense_categories_user_is_willing_to_stop": ("rent",)})
    data = bundle(protected, request("500"), history)
    trace = analyze_request(data, data.requests[0], EvidenceResult())
    assert trace.output.recommended_payment_method == "not_recommended"
    forged = trace.output.model_copy(update={"recommended_payment_method": "full_payment", "affordability_status": "affordable_with_plan",
                                           "payment_plan": f"{START}:500", "spending_changes_needed": "stop:event_9004"})
    report = validate_decision(data, data.requests[0], EvidenceResult(), forged)
    assert not report.valid and any("protected_category" in error for error in report.errors)


def test_independent_validator_rejects_mutated_amount_schedule_and_status() -> None:
    data = bundle()
    trace = analyze_request(data, data.requests[0], EvidenceResult())
    bad = trace.output.model_copy(update={"payment_plan": f"{START}:99999", "amount_safe_to_pay": D("900"), "affordability_status": "not_affordable"})
    report = validate_decision(data, data.requests[0], EvidenceResult(), bad)
    assert not report.valid
    assert any("plan_breaches_minimum_balance" in error for error in report.errors)


def test_independent_validator_revalidates_model_copy_schema() -> None:
    data = bundle()
    output = analyze_request(data, data.requests[0], EvidenceResult()).output
    forged = output.model_copy(update={"payment_plan": f"{START}:4e2"})
    report = validate_decision(data, data.requests[0], EvidenceResult(), forged)
    assert not report.valid and "output_schema" in report.errors[0]


@given(balance=st.integers(100, 100000), requested=st.integers(1, 100000), pending=st.integers(0, 100000))
def test_capacity_property_matches_minimum_surplus(balance: int, requested: int, pending: int) -> None:
    data = bundle(profile(str(balance)), request(str(requested)),
                  (event(1, START + timedelta(days=30), str(pending), status="pending"),))
    forecast = build_forecast(data, data.requests[0], EvidenceResult())
    safe, _ = calculate_capacity(forecast, D(requested))
    assert safe == min(D(requested), max(D(0), D(balance - pending - 100)))


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-1"])
def test_independent_parser_rejects_nonpositive_or_nonfinite(value: str) -> None:
    from buy_or_wait.validation import parse_payment_plan
    with pytest.raises(ValueError):
        parse_payment_plan(f"{START}:{value}")
