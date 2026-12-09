"""History-supported recurrence inference, with no labels or ID-dependent rules."""

from __future__ import annotations

import calendar
import hashlib
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from .evidence_types import AtomicFact
from .finance_types import HistoryObservation, RecurringSeries
from .models import FinancialEvent

AMOUNT_POLICIES = (
    "last", "mean_last_3", "median_last_3", "mean_all", "p75_recent", "max_last_3"
)
CENT = Decimal("0.01")


def normalize_description(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold()))


def numeric_id(value: str | None) -> tuple[int, str]:
    if value is None:
        return (0, "")
    match = re.search(r"(\d+)$", value)
    return (int(match.group(1)), value) if match else (0, value)


def add_month(value: date, count: int = 1, anchor_day: int | None = None) -> date:
    month_number = value.year * 12 + value.month - 1 + count
    year, month_zero = divmod(month_number, 12)
    month = month_zero + 1
    day = min(anchor_day or value.day, calendar.monthrange(year, month)[1])
    return date(year, month, day)


def estimate_amount(amounts: Sequence[Decimal], policy: str) -> Decimal:
    if not amounts:
        raise ValueError("Cannot estimate an empty amount history")
    if policy not in AMOUNT_POLICIES:
        raise ValueError(f"Unknown recurrence amount policy: {policy}")
    recent = amounts[-3:]
    if policy == "last":
        result = amounts[-1]
    elif policy == "mean_last_3":
        result = sum(recent, Decimal("0")) / len(recent)
    elif policy == "median_last_3":
        ordered = sorted(recent)
        middle = len(ordered) // 2
        result = ordered[middle] if len(ordered) % 2 else (
            ordered[middle - 1] + ordered[middle]
        ) / 2
    elif policy == "mean_all":
        result = sum(amounts, Decimal("0")) / len(amounts)
    elif policy == "p75_recent":
        ordered = sorted(amounts[-8:])
        # Nearest-rank quantile avoids float interpolation of monetary values.
        result = ordered[(3 * len(ordered) + 3) // 4 - 1]
    else:
        result = max(recent)
    return result.quantize(CENT, rounding=ROUND_HALF_UP)


def _monthly_transition(left: date, right: date) -> bool:
    return (right.year * 12 + right.month) - (left.year * 12 + left.month) == 1 and abs(
        (right - add_month(left)).days
    ) <= 3


def _series_id(parts: Iterable[str]) -> str:
    return "series_" + hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()[:20]


def infer_series(
    events: Sequence[FinancialEvent],
    request_date: date,
    resolved_amounts: Mapping[str, Decimal] | None = None,
    policy: str = "mean_last_3",
    facts: Sequence[AtomicFact] = (),
) -> tuple[RecurringSeries, ...]:
    """Infer settled monthly series first, then repeated category spending.

    Missing media amounts are omitted from history, never converted to zero.
    Only salary may become recurring credit. Historical lifecycle proceeds and
    event-targeted one-off evidence are excluded before recurrence detection.
    """
    if policy not in AMOUNT_POLICIES:
        raise ValueError(f"Unknown recurrence amount policy: {policy}")
    amounts = resolved_amounts or {}
    excluded = {
        fact.target_event_id for fact in facts
        if fact.action in {"classify_one_off", "cancel", "ignore"} and fact.target_event_id
    }
    history: list[tuple[FinancialEvent, Decimal]] = []
    for event in events:
        if event.status != "settled" or event.settlement_date is None:
            continue
        if event.settlement_date > request_date or event.event_id in excluded:
            continue
        if event.direction not in {"debit", "credit"}:
            continue
        if event.direction == "credit" and event.category != "salary":
            continue
        amount = amounts.get(event.event_id, event.amount)
        if amount is None or amount <= 0:
            continue
        history.append((event, amount))
    history.sort(key=lambda pair: (pair[0].settlement_date or date.min, numeric_id(pair[0].event_id)))
    monthly_groups: dict[tuple[str, ...], list[tuple[FinancialEvent, Decimal]]] = defaultdict(list)
    for event, amount in history:
        key: tuple[str, ...] = (
            normalize_description(event.description), str(event.category),
            str(event.direction), str(event.currency), str(event.flexibility),
        )
        monthly_groups[key].append((event, amount))
    consumed: set[str] = set()
    series: list[RecurringSeries] = []
    for key, observations in monthly_groups.items():
        if len(observations) < 4:
            continue
        dates = [event.settlement_date for event, _ in observations]
        if any(value is None for value in dates):
            continue
        clean_dates = [value for value in dates if value is not None]
        recent_supported = all(_monthly_transition(left, right) for left, right in zip(clean_dates[-4:-1], clean_dates[-3:], strict=True))
        if not recent_supported:
            delayed_salary = key[2] == "credit" and key[1] == "salary" and any(
                fact.action == "delay" and fact.category == "salary" for fact in facts
            )
            transitions = list(zip(clean_dates[-5:-1], clean_dates[-4:], strict=False))
            if not delayed_salary or len(clean_dates) < 5 or sum(_monthly_transition(left, right) for left, right in transitions) < 3:
                continue
        latest, latest_amount = observations[-1]
        # A single exceptional payroll followed by an explicit restoration of
        # the established amount does not redefine all later regular payrolls.
        if latest.direction == "credit" and latest.category == "salary":
            earlier_amounts = [amount for _, amount in observations[:-1]]
            amount_counts = Counter(earlier_amounts)
            established = amount_counts.most_common(1)
            if established and established[0][1] >= 3 and latest_amount != established[0][0] and any(
                fact.category == "salary" and fact.action in {"amend", "confirm"}
                and fact.recurrence == "once" and fact.amount == established[0][0] for fact in facts
            ):
                latest_amount = established[0][0]
        last_date = clean_dates[-1]
        # A cycle whose projected date precedes the opening snapshot is stale.
        if add_month(last_date) < request_date:
            continue
        consumed.update(event.event_id for event, _ in observations)
        series.append(RecurringSeries(
            series_id=_series_id(key), reference_event_id=latest.event_id,
            description=latest.description, category=str(latest.category),
            direction="credit" if latest.direction == "credit" else "debit",
            currency=str(latest.currency), kind="monthly", amount=latest_amount,
            last_date=last_date, anchor_day=last_date.day,
            flexibility=str(latest.flexibility), minimum_allowed_amount=latest.minimum_allowed_amount,
            observations=tuple(HistoryObservation(event_id=event.event_id, date=event.settlement_date, amount=amount)
                               for event, amount in observations if event.settlement_date is not None),
        ))
    variable_groups: dict[tuple[str, ...], list[tuple[FinancialEvent, Decimal]]] = defaultdict(list)
    for event, amount in history:
        if event.event_id in consumed or event.direction != "debit":
            continue
        if event.event_type not in {"expense", "subscription", "debt_payment"}:
            continue
        variable_groups[(str(event.category), str(event.currency), str(event.flexibility))].append((event, amount))
    for key, observations in variable_groups.items():
        if len(observations) < 6:
            continue
        variable_dates = [event.settlement_date for event, _ in observations if event.settlement_date is not None]
        gaps = [(right - left).days for left, right in zip(variable_dates, variable_dates[1:], strict=False)][-8:]
        counts = Counter(gaps)
        if not counts:
            continue
        cadence, frequency = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0]
        if not 3 <= cadence <= 21 or frequency < 4:
            continue
        latest, _ = observations[-1]
        last_date = variable_dates[-1]
        if last_date + timedelta(days=cadence) < request_date:
            continue
        series.append(RecurringSeries(
            series_id=_series_id(("variable", *key)), reference_event_id=latest.event_id,
            description=latest.description, category=str(latest.category), direction="debit",
            currency=str(latest.currency), kind="short_cadence",
            amount=estimate_amount([amount for _, amount in observations], policy),
            last_date=last_date, anchor_day=last_date.day, cadence_days=cadence,
            flexibility=str(latest.flexibility), minimum_allowed_amount=latest.minimum_allowed_amount,
            observations=tuple(HistoryObservation(event_id=event.event_id, date=event.settlement_date, amount=amount)
                               for event, amount in observations if event.settlement_date is not None),
        ))
    return tuple(sorted(series, key=lambda item: numeric_id(item.reference_event_id)))


def occurrence_dates(series: RecurringSeries, start: date, end: date) -> tuple[date, ...]:
    """Return future occurrence dates anchored to observed calendar/cadence."""
    result: list[date] = []
    occurrence = (
        add_month(series.last_date, anchor_day=series.anchor_day) if series.kind == "monthly"
        else series.last_date + timedelta(days=series.cadence_days or 0)
    )
    while occurrence <= end:
        if occurrence >= start:
            result.append(occurrence)
        occurrence = (
            add_month(occurrence, anchor_day=series.anchor_day) if series.kind == "monthly"
            else occurrence + timedelta(days=series.cadence_days or 0)
        )
    return tuple(result)
