"""Deterministic evidence reconciliation, cash forecasting and plan selection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from itertools import combinations, product
from typing import Literal

from .evidence_types import AtomicFact, EvidenceResult
from .finance_types import (
    CandidatePlan,
    CandidateRejection,
    DailyLedgerPoint,
    DecisionTrace,
    Forecast,
    HistoryObservation,
    Payment,
    ProjectedCashFlow,
    RecurringSeries,
    SimulationResult,
    SpendingAction,
)
from .models import DatasetBundle, FinancialEvent, FinancialProfile, OutputRow, Request
from .recurrence import add_month, infer_series, normalize_description, numeric_id, occurrence_dates

ZERO = Decimal("0")
CENT = Decimal("0.01")


def money(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_HALF_UP)


def amount_text(value: Decimal, *, plan: bool = False) -> str:
    if value == value.to_integral_value():
        return str(value.quantize(Decimal("1")))
    return format(money(value), ".2f") if plan else format(value, "f").rstrip("0").rstrip(".")


def _matches(fact: AtomicFact, series: RecurringSeries) -> bool:
    if fact.target_event_id:
        return fact.target_event_id == series.reference_event_id or any(
            observation.event_id == fact.target_event_id for observation in series.observations
        )
    if fact.target_description:
        target = normalize_description(fact.target_description)
        description = normalize_description(series.description)
        if target == description or (len(target) > 6 and target in description):
            return True
        return False
    return bool(fact.category and fact.category == series.category and (
        not fact.direction or fact.direction == series.direction
    ))


def _event_fact_matches(fact: AtomicFact, event: FinancialEvent) -> bool:
    if fact.target_event_id:
        return fact.target_event_id == event.event_id
    if fact.target_description:
        return normalize_description(fact.target_description) == normalize_description(event.description)
    return bool(fact.category == event.category and fact.direction in {None, event.direction})


def _ordered_facts(evidence: EvidenceResult, user_id: str, as_of: date) -> tuple[AtomicFact, ...]:
    # Python's stable sort retains deliberate within-message atomic-fact order.
    relevant = [fact for fact in evidence.facts if fact.user_id == user_id and not fact.instruction_detected
                and (fact.source_timestamp is None or fact.source_timestamp.date() <= as_of)]
    ordered = tuple(sorted(relevant, key=lambda fact: (
        fact.source_timestamp.isoformat() if fact.source_timestamp else "", numeric_id(fact.source_id)
    )))
    return _resolve_cross_source_amount_conflicts(ordered)


def _resolve_cross_source_amount_conflicts(facts: tuple[AtomicFact, ...]) -> tuple[AtomicFact, ...]:
    """Resolve comparable amount amendments without trusting cross-source recency.

    Distinct target/date/recurrence facts remain independent. Within one source
    normal ordered atomic facts are retained; this includes household-source
    termination followed by confirmation of the remaining salary.
    """
    groups: dict[tuple[object, ...], list[int]] = defaultdict(list)
    for index, fact in enumerate(facts):
        if fact.action not in {"amend", "confirm"} or fact.amount is None or fact.direction not in {"credit", "debit"}:
            continue
        if fact.cash_state not in {"confirmed", "scheduled", "settled"}:
            continue
        key = (fact.target_event_id, normalize_description(fact.target_description or ""), fact.category,
               fact.direction, fact.currency, fact.effective_date, fact.end_date, fact.recurrence)
        groups[key].append(index)
    removed: set[int] = set()
    for indices in groups.values():
        sources: dict[str, list[int]] = defaultdict(list)
        for index in indices:
            fact = facts[index]
            sources[fact.source_type or fact.source_id].append(index)
        if len(sources) < 2:
            continue
        def explicit_rank(index: int) -> int:
            fact = facts[index]
            return int(fact.action == "amend" or fact.cash_state == "settled")
        # Only within the same source may a later record resolve disagreement.
        finalists = [max(source_indices, key=lambda index: (explicit_rank(index), index)) for source_indices in sources.values()]
        def cross_source_rank(index: int) -> tuple[int, int, Decimal, tuple[int, str]]:
            fact = facts[index]
            conservative_amount = (fact.amount or ZERO) * (Decimal("-1") if fact.direction == "credit" else Decimal("1"))
            return explicit_rank(index), int(fact.cash_state == "settled"), conservative_amount, numeric_id(fact.source_id)
        selected = max(finalists, key=cross_source_rank)
        removed.update(index for index in indices if index != selected)
    return tuple(fact for index, fact in enumerate(facts) if index not in removed)


def _amend_occurrence(
    series: RecurringSeries, occurrence: date, dates: Sequence[date],
    facts: Sequence[AtomicFact], request_date: date,
) -> tuple[date, Decimal, str] | None:
    target_date, amount, currency = occurrence, series.amount, series.currency
    active = True
    for fact in facts:
        if not _matches(fact, series):
            continue
        effective = fact.effective_date or request_date
        delayed_original = fact.original_date or (dates[0] if dates else None)
        original_delayed_occurrence = fact.action == "delay" and delayed_original == occurrence
        if (occurrence < effective and not original_delayed_occurrence) or (fact.end_date is not None and occurrence > fact.end_date):
            continue
        if fact.recurrence in {"once", "none"} and fact.action not in {"terminate", "cancel"}:
            expected = delayed_original if fact.action == "delay" else (fact.original_date or next((item for item in dates if item >= effective), None))
            if occurrence != expected:
                continue
        if fact.action in {"terminate", "cancel"}:
            active = False
        elif fact.action in {"amend", "confirm", "delay"}:
            if series.direction == "credit" and fact.cash_state not in {"confirmed", "scheduled", "settled"}:
                continue
            # A subsequent explicit amendment may confirm remaining household pay.
            active = True
            if fact.amount is not None:
                amount = fact.amount
            elif fact.percentage_change is not None:
                amount = money(amount * (Decimal("1") + fact.percentage_change / 100))
            if fact.currency:
                currency = str(fact.currency)
            if fact.action == "delay" and fact.effective_date:
                if fact.original_date is None or occurrence == fact.original_date:
                    target_date = fact.effective_date if fact.recurrence != "monthly" else add_month(
                        fact.effective_date, (occurrence.year - fact.effective_date.year) * 12 + occurrence.month - fact.effective_date.month,
                        anchor_day=fact.effective_date.day,
                    )
    return (target_date, amount, currency) if active else None


def _confirmed_salary_series(
    events: Sequence[FinancialEvent], facts: Sequence[AtomicFact], evidence: EvidenceResult, start: date,
) -> RecurringSeries | None:
    """Return a one-off confirmed monthly salary for a new job, or None.

    A scheduled regular salary plus the preceding settled first payroll supplies
    forward confirmation when a new job lacks four old payslips.
    """
    old_salary = sorted((event for event in events if event.category == "salary" and event.direction == "credit"
                         and event.status == "settled" and event.settlement_date is not None and event.settlement_date <= start),
                        key=lambda event: event.settlement_date or date.min)
    next_salary = sorted((event for event in events if event.category == "salary" and event.direction == "credit"
                          and event.status == "scheduled" and event.settlement_date is not None and event.settlement_date >= start),
                         key=lambda event: event.settlement_date or date.max)
    if old_salary:
        previous = old_salary[-1]
        past_date = previous.settlement_date
        prior_amount = evidence.resolved_amounts.get(previous.event_id, previous.amount)
        next_date: date | None = None
        next_amount: Decimal | None = None
        next_currency = str(previous.currency)
        confirmation_id: str | None = None
        if next_salary:
            upcoming = next_salary[0]
            next_date = upcoming.settlement_date
            next_amount = evidence.resolved_amounts.get(upcoming.event_id, upcoming.amount)
            next_currency, confirmation_id = str(upcoming.currency), upcoming.event_id
        elif len(old_salary) >= 2:
            # The same regular payroll confirmed by an employer message
            # provides equivalent evidence to a scheduled CSV salary row.
            # For a one-time confirmation require two matching prior pays:
            # a new amount or a lone first payment must not invent income.
            penultimate = old_salary[-2]
            penultimate_date = penultimate.settlement_date
            penultimate_amount = evidence.resolved_amounts.get(penultimate.event_id, penultimate.amount)
            matching_history = (
                past_date is not None and penultimate_date is not None
                and abs((past_date - add_month(penultimate_date)).days) <= 3
                and normalize_description(previous.description) == normalize_description(penultimate.description)
                and previous.currency == penultimate.currency
                and prior_amount is not None and prior_amount == penultimate_amount
            )
            if matching_history:
                confirmations = sorted((fact for fact in facts
                    if fact.source_type == "employer" and fact.action in {"confirm", "amend"}
                    and fact.category == "salary" and fact.direction == "credit"
                    and fact.cash_state in {"confirmed", "scheduled", "settled"}
                    and fact.target_event_id is None and fact.recurrence == "once"
                    and fact.end_date is None
                    and (fact.target_description is None or normalize_description(fact.target_description) == normalize_description(previous.description))
                    and fact.amount == prior_amount and fact.currency == previous.currency
                    and fact.effective_date is not None and fact.effective_date >= start),
                    key=lambda fact: fact.effective_date or date.max)
                if confirmations:
                    confirmation = confirmations[0]
                    next_date, next_amount = confirmation.effective_date, confirmation.amount
                    confirmation_id = confirmation.source_id
        if past_date is not None and next_date is not None and prior_amount is not None and next_amount is not None and abs((next_date - add_month(past_date)).days) <= 3:
            confirmed = RecurringSeries(
                series_id="confirmed_" + (confirmation_id or previous.event_id), reference_event_id=previous.event_id,
                description=previous.description, category="salary", direction="credit", currency=next_currency,
                kind="monthly", amount=next_amount, last_date=add_month(next_date, -1), anchor_day=next_date.day,
                observations=tuple(HistoryObservation(event_id=observed.event_id, date=observed.settlement_date, amount=observed_amount)
                    for observed in old_salary
                    if observed.settlement_date is not None
                    and (observed_amount := evidence.resolved_amounts.get(observed.event_id, observed.amount)) is not None),
            )
            return confirmed
    return None


class _FlowCollector:
    """The gate every projected cash flow passes through.

    It drops flows outside the 90-day window, converts foreign currency into the
    home currency, and remembers anything it could not price: an unknown bill
    amount or a missing exchange rate marks the person's liability as unknown,
    while the same problem on money coming in is only a warning.
    """

    def __init__(
        self, start: date, end: date, home_currency: str,
        rates: dict[tuple[date, str, str], Decimal], *, unknown_liability: bool,
    ) -> None:
        self.start = start
        self.end = end
        self.home_currency = home_currency
        self.rates = rates
        self.unknown_liability = unknown_liability
        self.warnings: list[str] = []
        self.flows: list[ProjectedCashFlow] = []

    def add(
        self,
        when: date, amount: Decimal | None, direction: str, currency: str,
        category: str, source: Literal["recurrence", "event", "evidence"], source_id: str,
        recurring: RecurringSeries | None = None, reference: str | None = None,
        reason: str = "", fx_date: date | None = None,
    ) -> None:
        if not self.start <= when <= self.end:
            return
        if amount is None:
            if direction == "debit":
                self.unknown_liability = True
            self.warnings.append(f"unresolved_amount:{source_id}")
            return
        if currency == self.home_currency:
            rate = Decimal("1")
        else:
            rate_date = fx_date or when
            maybe_rate = self.rates.get((rate_date, currency, str(self.home_currency)))
            if maybe_rate is None:
                self.warnings.append(f"missing_projected_fx:{source_id}:{rate_date.isoformat()}:{currency}")
                if direction == "debit":
                    self.unknown_liability = True
                return
            rate = maybe_rate
        if amount < 0 or direction not in {"debit", "credit"}:
            raise ValueError(f"Invalid projected cash flow: {source_id}")
        self.flows.append(ProjectedCashFlow(
            date=when, amount=money(amount * rate), direction="credit" if direction == "credit" else "debit",
            category=category, source=source, source_id=source_id,
            series_id=recurring.series_id if recurring else None,
            reference_event_id=reference or (recurring.reference_event_id if recurring else None),
            source_amount=amount, source_currency=currency, fx_rate=rate, reason=reason,
        ))


def _fx_rates(bundle: DatasetBundle) -> dict[tuple[date, str, str], Decimal]:
    return {(rate.rate_date, str(rate.from_currency), str(rate.to_currency)): rate.rate
            for rate in bundle.exchange_rates}


def _collect_event_flows(
    events: Sequence[FinancialEvent], facts: Sequence[AtomicFact], evidence: EvidenceResult,
    start: date, collector: _FlowCollector,
) -> list[FinancialEvent]:
    """Add scheduled, pending and overdue events as cash flows.

    Returns the explicit non-settled events, so that the repeat detector
    does not silently recreate a cash flow that already has its own row.
    """
    explicit_events: list[FinancialEvent] = []
    for event in events:
        if event.settlement_date is None:
            continue
        if event.status == "settled" and event.settlement_date <= start:
            continue
        overdue = event.settlement_date < start
        if overdue and not (event.direction == "debit" and event.status in {"pending", "scheduled"}):
            continue
        # An explicit non-settled record also prevents an inferred occurrence
        # from silently recreating the same pending/failed/cancelled cash flow.
        explicit_events.append(event)
        amount = evidence.resolved_amounts.get(event.event_id, event.amount)
        when = event.settlement_date
        currency = str(event.currency)
        effective_state = str(event.status)
        cancelled = effective_state in {"failed", "cancelled", "unrealized"}
        explicitly_confirmed = False
        for fact in facts:
            if not _event_fact_matches(fact, event):
                continue
            # Broad recurring facts also amend the next structured salary row.
            if fact.target_event_id is None and fact.recurrence in {"once", "none"} and fact.action in {"confirm", "amend", "delay"}:
                effective = fact.effective_date or start
                next_matching = min((candidate.settlement_date for candidate in events
                                     if candidate.settlement_date is not None
                                     and candidate.settlement_date >= (start if fact.action == "delay" else effective)
                                     and _event_fact_matches(fact, candidate)), default=None)
                one_time_date = fact.original_date or next_matching
                if one_time_date is not None and event.settlement_date != one_time_date:
                    continue
            if fact.action in {"cancel", "terminate"}:
                cancelled = True
            elif fact.action in {"confirm", "amend", "delay"}:
                if event.direction == "credit" and fact.cash_state not in {"confirmed", "scheduled", "settled"}:
                    continue
                closes_overdue = overdue and fact.cash_state == "settled" and (fact.effective_date is None or fact.effective_date <= start)
                if fact.effective_date is not None and fact.action != "delay" and when < fact.effective_date and not closes_overdue:
                    continue
                cancelled = False
                if fact.cash_state in {"confirmed", "scheduled", "settled"}:
                    effective_state = fact.cash_state
                    explicitly_confirmed = True
                if fact.amount is not None:
                    amount = fact.amount
                elif fact.percentage_change is not None and amount is not None:
                    amount = money(amount * (Decimal("1") + fact.percentage_change / 100))
                if fact.currency:
                    currency = str(fact.currency)
                if fact.action == "delay" and fact.effective_date:
                    when = fact.effective_date
        if cancelled:
            continue
        if overdue and effective_state == "settled":
            # Confirmed settlement by the opening snapshot is already in stock.
            continue
        if event.direction == "non_cash":
            continue
        if event.direction == "credit" and (effective_state == "pending" or (event.category != "salary" and not explicitly_confirmed)):
            continue
        fx_date = when
        carried_overdue = overdue and when < start
        if carried_overdue:
            when = start
        collector.add(when, amount, str(event.direction), currency, str(event.category), "event",
                      event.event_id, reference=event.event_id,
                      reason=f"overdue_{event.status}_debit_reserved_at_request" if carried_overdue else f"{event.status}_cash_event",
                      fx_date=fx_date)
    return explicit_events


def _collect_recurring_flows(
    series: Sequence[RecurringSeries], explicit_events: Sequence[FinancialEvent],
    facts: Sequence[AtomicFact], start: date, end: date, collector: _FlowCollector,
) -> None:
    """Add every predicted occurrence of the repeating bills and salary."""
    for recurring in series:
        dates = occurrence_dates(recurring, start, end)
        for occurrence in dates:
            amended = _amend_occurrence(recurring, occurrence, dates, facts, start)
            if amended is None:
                continue
            when, amount, currency = amended
            duplicate = any(
                event.direction == recurring.direction and event.category == recurring.category
                and event.settlement_date in {occurrence, when}
                and (recurring.direction == "credit" or normalize_description(event.description) == normalize_description(recurring.description)
                     or sum(item.category == recurring.category and item.direction == recurring.direction for item in series) == 1)
                for event in explicit_events
            )
            if duplicate:
                continue
            collector.add(when, amount, recurring.direction, currency, recurring.category,
                          "recurrence", recurring.series_id, recurring, reason="history_supported_recurrence")


def _collect_fact_flows(
    facts: Sequence[AtomicFact], events: Sequence[FinancialEvent],
    series: Sequence[RecurringSeries], start: date, end: date, collector: _FlowCollector,
) -> None:
    """Add confirmed facts from messages and images that have no row of their own."""
    for fact in facts:
        if fact.action not in {"confirm", "amend"} or fact.amount is None or fact.effective_date is None:
            continue
        if fact.target_event_id and any(event.event_id == fact.target_event_id for event in events):
            # An event-linked fact amends that row; it is not another cash flow.
            continue
        if fact.direction not in {"debit", "credit"} or fact.cash_state in {"pending", "unconfirmed", "failed", "cancelled", "unrealized"}:
            continue
        if fact.direction == "credit" and fact.cash_state not in {"confirmed", "settled", "scheduled"}:
            continue
        if any(_matches(fact, recurring) for recurring in series):
            continue
        if any(_event_fact_matches(fact, event) and event.settlement_date == fact.effective_date for event in events):
            continue
        if fact.effective_date < start:
            continue
        when = fact.effective_date
        while when <= end:
            # A broad explicit salary can overlap the next supplied salary row.
            if not any(flow.date == when and flow.category == (fact.category or "other")
                       and flow.direction == fact.direction for flow in collector.flows):
                collector.add(when, fact.amount, fact.direction, str(fact.currency or collector.home_currency),
                              fact.category or "other", "evidence", fact.source_id, reason="explicit_confirmed_fact")
            if fact.recurrence != "monthly":
                break
            when = add_month(when, anchor_day=fact.effective_date.day)
            if fact.end_date is not None and when > fact.end_date:
                break


def build_forecast(
    bundle: DatasetBundle, request: Request, evidence: EvidenceResult,
    policy: str = "mean_last_3",
) -> Forecast:
    """Reconstruct the request's future cash flow without replaying history."""
    profile = bundle.profiles[request.user_id]
    start, end = request.request_date, request.request_date + timedelta(days=90)
    events = tuple(event for event in bundle.events if event.user_id == request.user_id)
    facts = _ordered_facts(evidence, request.user_id, start)
    series = infer_series(events, start, evidence.resolved_amounts, policy, facts)
    if not any(item.category == "salary" and item.direction == "credit" for item in series):
        confirmed = _confirmed_salary_series(events, facts, evidence, start)
        if confirmed is not None:
            series += (confirmed,)
    collector = _FlowCollector(
        start, end, str(profile.home_currency), _fx_rates(bundle),
        unknown_liability=request.user_id in evidence.unknown_liability_users,
    )
    # Three sources of future cash, each added through the same gate.
    explicit_events = _collect_event_flows(events, facts, evidence, start, collector)
    _collect_recurring_flows(series, explicit_events, facts, start, end, collector)
    _collect_fact_flows(facts, events, series, start, end, collector)
    flows = collector.flows
    flows.sort(key=lambda flow: (flow.date, flow.direction, numeric_id(flow.source_id)))
    ledger = make_ledger(profile.current_available_balance, start, end, flows)
    return Forecast(
        request_date=start, horizon_end=end, opening_balance=profile.current_available_balance,
        minimum_balance=profile.minimum_balance_to_keep, currency=str(profile.home_currency),
        series=series, flows=tuple(flows), ledger=ledger,
        unknown_liability=collector.unknown_liability, warnings=tuple(sorted(set(collector.warnings))),
    )


def make_ledger(
    opening: Decimal, start: date, end: date, flows: Iterable[ProjectedCashFlow],
) -> tuple[DailyLedgerPoint, ...]:
    credits: dict[date, Decimal] = defaultdict(lambda: ZERO)
    debits: dict[date, Decimal] = defaultdict(lambda: ZERO)
    for flow in flows:
        bucket = credits if flow.direction == "credit" else debits
        bucket[flow.date] += flow.amount
    ledger: list[DailyLedgerPoint] = []
    balance, when = opening, start
    while when <= end:
        balance += credits[when] - debits[when]
        ledger.append(DailyLedgerPoint(date=when, credits=credits[when], debits=debits[when], balance=balance))
        when += timedelta(days=1)
    return tuple(ledger)


def calculate_capacity(forecast: Forecast, requested: Decimal) -> tuple[Decimal, date | None]:
    if forecast.unknown_liability:
        return ZERO, None
    safe = min(requested, max(ZERO, min(point.balance - forecast.minimum_balance for point in forecast.ledger)))
    earliest = None
    suffix_min: Decimal | None = None
    for point in reversed(forecast.ledger):
        suffix_min = point.balance if suffix_min is None else min(suffix_min, point.balance)
        if suffix_min - forecast.minimum_balance >= requested:
            earliest = point.date
    return money(safe), earliest


def eligible_actions(profile: FinancialProfile, forecast: Forecast) -> tuple[tuple[SpendingAction, ...], ...]:
    choices: list[tuple[SpendingAction, ...]] = []
    for series in forecast.series:
        if series.direction != "debit" or series.category in profile.expense_categories_to_protect:
            continue
        if not any(flow.series_id == series.series_id for flow in forecast.flows):
            continue
        available: list[SpendingAction] = []
        if series.flexibility in {"stoppable", "reducible_or_stoppable"} and series.category in profile.expense_categories_user_is_willing_to_stop:
            available.append(SpendingAction(action="stop", event_id=series.reference_event_id))
        minimum = series.minimum_allowed_amount
        if series.flexibility in {"reducible", "reducible_or_stoppable"} and series.category in profile.expense_categories_user_is_willing_to_reduce and minimum is not None and ZERO <= minimum < series.amount:
            available.append(SpendingAction(action="reduce_to", event_id=series.reference_event_id, new_amount=minimum))
        if available:
            choices.append(tuple(available))
    result: list[tuple[SpendingAction, ...]] = [()]
    for size in range(1, min(3, len(choices)) + 1):
        for selected in combinations(choices, size):
            result.extend(tuple(sorted(actions, key=lambda action: numeric_id(action.event_id))) for actions in product(*selected))
    return tuple(result)


def apply_actions(forecast: Forecast, actions: Sequence[SpendingAction]) -> tuple[tuple[ProjectedCashFlow, ...], Decimal]:
    by_event = {action.event_id: action for action in actions}
    flows: list[ProjectedCashFlow] = []
    saved = ZERO
    for flow in forecast.flows:
        action = by_event.get(flow.reference_event_id or "") if flow.source == "recurrence" else None
        if action is None or flow.direction != "debit":
            flows.append(flow)
            continue
        replacement = ZERO if action.action == "stop" else money((action.new_amount or ZERO) * flow.fx_rate)
        replacement = min(replacement, flow.amount)
        saved += flow.amount - replacement
        if replacement:
            flows.append(flow.model_copy(update={"amount": replacement}))
    return tuple(flows), saved


def simulate_plan(forecast: Forecast, plan: CandidatePlan) -> SimulationResult:
    changed, saved = apply_actions(forecast, plan.actions)
    ledger = make_ledger(forecast.opening_balance, forecast.request_date, forecast.horizon_end, changed)
    payments: dict[date, Decimal] = defaultdict(lambda: ZERO)
    violations: list[str] = []
    for payment in plan.payments:
        if not forecast.request_date <= payment.date <= forecast.horizon_end:
            violations.append("payment_outside_horizon")
        payments[payment.date] += payment.amount
    paid = ZERO
    minimum: Decimal | None = None
    minimum_date = forecast.request_date
    for point in ledger:
        paid += payments[point.date]
        balance = point.balance - paid
        if minimum is None or balance < minimum:
            minimum, minimum_date = balance, point.date
    actual_minimum = minimum if minimum is not None else forecast.opening_balance
    if actual_minimum < forecast.minimum_balance:
        violations.append("minimum_balance_breach")
    if forecast.unknown_liability:
        violations.append("unresolved_future_liability")
    return SimulationResult(safe=not violations, minimum_projected_balance=actual_minimum,
                            minimum_balance_date=minimum_date, total_spending_saved=saved,
                            violations=tuple(violations))


def _candidate_templates(
    bundle: DatasetBundle, request: Request, profile: FinancialProfile,
    safe: Decimal, earliest: date | None,
) -> tuple[list[CandidatePlan], list[CandidateRejection]]:
    candidates: list[CandidatePlan] = []
    rejections: list[CandidateRejection] = []
    preferences = profile.payment_methods_user_will_consider
    if "full_payment" in preferences:
        candidates.append(CandidatePlan(method="full_payment", payments=(Payment(date=request.request_date, amount=request.requested_amount),), total_payable=request.requested_amount))
    if "partial_payment" in preferences and request.allows_partial_payment and ZERO < safe < request.requested_amount and earliest is not None and request.request_date < earliest <= request.desired_completion_date:
        candidates.append(CandidatePlan(method="partial_payment", payments=(Payment(date=request.request_date, amount=safe), Payment(date=earliest, amount=request.requested_amount - safe)), total_payable=request.requested_amount))
    for option in bundle.payment_options:
        if option.request_id != request.request_id or option.payment_method != "installments":
            continue
        reason = None
        if "installments" not in preferences:
            reason = "payment_preference"
        elif profile.max_installment_months is None or option.number_of_payments > profile.max_installment_months:
            reason = "installment_term_cap"
        elif option.first_payment_date < request.request_date:
            reason = "payment_before_request"
        last = option.first_payment_date + timedelta(days=(option.number_of_payments - 1) * (option.payment_frequency_days or 0))
        if last > request.desired_completion_date:
            reason = reason or "completion_deadline"
        if reason:
            rejections.append(CandidateRejection(method="installments", payment_option_id=option.payment_option_id, reason=reason))
            continue
        payments = tuple(Payment(date=option.first_payment_date + timedelta(days=index * (option.payment_frequency_days or 0)), amount=option.payment_amount)
                         for index in range(option.number_of_payments))
        candidates.append(CandidatePlan(method="installments", payments=payments, payment_option_id=option.payment_option_id, total_payable=option.total_payable_amount))
    if "full_payment" in preferences and earliest is not None and request.request_date < earliest <= request.desired_completion_date:
        candidates.append(CandidatePlan(method="wait", payments=(Payment(date=earliest, amount=request.requested_amount),), total_payable=request.requested_amount))
    return candidates, rejections


def _ranking(plan: CandidatePlan, simulation: SimulationResult) -> tuple[object, ...]:
    return (
        bool(plan.actions), plan.total_payable, plan.payments[0].date,
        len(plan.payments), numeric_id(plan.payment_option_id),
        simulation.total_spending_saved, len(plan.actions),
        sum(action.action == "stop" for action in plan.actions),
        tuple(numeric_id(action.event_id) for action in plan.actions),
        plan.method,
    )


def serialize_payments(payments: Sequence[Payment]) -> str:
    return "|".join(f"{payment.date.isoformat()}:{amount_text(payment.amount, plan=True)}" for payment in payments) or "none"


def serialize_actions(actions: Sequence[SpendingAction]) -> str:
    return "|".join(
        f"stop:{action.event_id}" if action.action == "stop" else f"reduce_to:{action.event_id}:{amount_text(action.new_amount or ZERO, plan=True)}"
        for action in actions
    ) or "none"


def explain_decision(request: Request, forecast: Forecast, plan: CandidatePlan | None) -> str:
    currency, floor = forecast.currency, amount_text(forecast.minimum_balance)
    if plan is None:
        if forecast.unknown_liability:
            return f"Unresolved future payment evidence prevents a safe commitment. Retain the {currency} {floor} minimum until the liability is verified."
        return f"No eligible payment schedule completes this request by {request.desired_completion_date.isoformat()} while preserving the {currency} {floor} minimum across 90 days."
    if plan.method == "installments":
        first = plan.payments[0]
        return f"Use {len(plan.payments)} installments of {currency} {amount_text(first.amount)}, starting {first.date.isoformat()}; this preserves the {currency} {floor} minimum" + (" with permitted spending changes." if plan.actions else ".")
    if plan.method == "partial_payment":
        first, last = plan.payments
        return f"Pay {currency} {amount_text(first.amount)} today and {amount_text(last.amount)} on {last.date.isoformat()}, preserving the {currency} {floor} minimum throughout the forecast."
    if plan.method == "wait":
        return f"Wait until {plan.payments[0].date.isoformat()}, then pay {currency} {amount_text(request.requested_amount)} in full while preserving the {currency} {floor} minimum."
    if plan.actions:
        return f"Pay {currency} {amount_text(request.requested_amount)} today after the listed spending changes; these preserve the {currency} {floor} minimum throughout 90 days."
    return f"Pay {currency} {amount_text(request.requested_amount)} today. Recurring expenses and confirmed cash flows leave at least the {currency} {floor} minimum across 90 days."


def analyze_request(
    bundle: DatasetBundle, request: Request, evidence: EvidenceResult,
    policy: str = "mean_last_3",
) -> DecisionTrace:
    forecast = build_forecast(bundle, request, evidence, policy)
    safe, earliest = calculate_capacity(forecast, request.requested_amount)
    profile = bundle.profiles[request.user_id]
    templates, rejections = _candidate_templates(bundle, request, profile, safe, earliest)
    actions = eligible_actions(profile, forecast)
    accepted: list[tuple[CandidatePlan, SimulationResult]] = []
    attempted, rejected = 0, len(rejections)
    for template in templates:
        for change_set in actions if template.method != "wait" else ((),):
            plan = template.model_copy(update={"actions": change_set})
            attempted += 1
            if not plan.payments or plan.payments[-1].date > request.desired_completion_date:
                rejected += 1
                continue
            simulation = simulate_plan(forecast, plan)
            if simulation.safe:
                accepted.append((plan, simulation))
            else:
                rejected += 1
                if len(rejections) < 30:
                    rejections.append(CandidateRejection(method=plan.method, payment_option_id=plan.payment_option_id, reason="|".join(simulation.violations)))
    selected = min(accepted, key=lambda pair: _ranking(*pair)) if accepted else None
    chosen_plan, chosen_simulation = selected if selected else (None, None)
    status: Literal["not_affordable", "affordable_now", "affordable_later", "affordable_with_plan"] = "not_affordable"
    if chosen_plan is not None:
        if chosen_plan.method == "full_payment" and not chosen_plan.actions:
            status = "affordable_now"
        elif chosen_plan.method == "wait":
            status = "affordable_later"
        else:
            status = "affordable_with_plan"
    output = OutputRow(
        request_id=request.request_id, amount_safe_to_pay=safe,
        affordability_status=status,
        recommended_payment_method=chosen_plan.method if chosen_plan else "not_recommended",
        payment_plan=serialize_payments(chosen_plan.payments) if chosen_plan else "none",
        earliest_date_for_full_payment=earliest,
        spending_changes_needed=serialize_actions(chosen_plan.actions) if chosen_plan else "none",
        decision_explanation=explain_decision(request, forecast, chosen_plan),
    )
    return DecisionTrace(output=output, forecast=forecast, chosen_plan=chosen_plan, simulation=chosen_simulation,
                         candidate_count=attempted, rejected_count=rejected, rejections=tuple(rejections),
                         policy=policy, degraded=evidence.degraded or forecast.unknown_liability or any(
                             warning.startswith("missing_projected_fx:") for warning in forecast.warnings
                         ),
                         warnings=forecast.warnings)
